#!/usr/bin/env bash
# Score base / SFT / GRPO against the held-out split end-to-end.
#
# For each model tag:
#   1. launch vllm_server.sh in the background (served_id = web-agent-rl/<tag>)
#   2. poll /v1/models until it responds or hit a timeout
#   3. run src.eval.completion_rate for that tag
#   4. kill the server + wait for the GPU to release VRAM
#
# A single scorecard.md is produced at the end spanning all tags.

set -euo pipefail
cd "$(dirname "$0")/.."

SFT_CHECKPOINT="${1:-checkpoints/sft/final}"
GRPO_CHECKPOINT="${2:-checkpoints/grpo/final}"
EVAL_JSONL="${EVAL_JSONL:-data/mind2web/test_task.jsonl}"
RESULTS_DIR="${RESULTS_DIR:-results}"
PORT="${PORT:-8000}"
BASE_URL="http://localhost:${PORT}/v1"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-600}"  # 10 min: cold vllm load for Qwen2.5-1.5B
REQUEST_RETRY="${REQUEST_RETRY:-5}"

if [ ! -f "$EVAL_JSONL" ]; then
  echo "ERROR: eval split missing at $EVAL_JSONL" >&2
  echo "Run stage 1 (mind2web data prep) first." >&2
  exit 2
fi

mkdir -p "$RESULTS_DIR"
LOG_DIR="$RESULTS_DIR/vllm-logs"
mkdir -p "$LOG_DIR"

wait_for_vllm() {
  # Python-urllib health check so the image does not need `curl` installed.
  # The modal_train image did not apt-install curl, which silently failed
  # every poll of the old `curl -fsS ...` version and tripped the deadline.
  local deadline=$(( SECONDS + HEALTH_TIMEOUT ))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if python -c "import sys, urllib.request; urllib.request.urlopen('${BASE_URL}/models', timeout=3).read(1); sys.exit(0)" > /dev/null 2>&1; then
      return 0
    fi
    sleep 5
  done
  return 1
}

run_one() {
  local tag="$1"
  local lora_path="$2"  # empty for base

  echo ""
  echo "===== eval tag=$tag ====="
  local log_file="$LOG_DIR/vllm-$tag.log"
  : > "$log_file"

  if [ -z "$lora_path" ]; then
    bash src/serve/vllm_server.sh "$tag" > "$log_file" 2>&1 &
  else
    if [ ! -d "$lora_path" ]; then
      echo "WARN: skipping $tag, checkpoint missing at $lora_path" >&2
      return 0
    fi
    bash src/serve/vllm_server.sh "$tag" "$lora_path" > "$log_file" 2>&1 &
  fi
  local vllm_pid=$!

  cleanup() {
    if kill -0 "$vllm_pid" 2>/dev/null; then
      echo "[eval] stopping vllm pid=$vllm_pid"
      kill "$vllm_pid" 2>/dev/null || true
      wait "$vllm_pid" 2>/dev/null || true
    fi
  }
  trap cleanup RETURN

  echo "[eval] vllm pid=$vllm_pid, waiting for /v1/models..."
  if ! wait_for_vllm; then
    echo "ERROR: vllm did not come up within ${HEALTH_TIMEOUT}s for tag=$tag" >&2
    echo "tail of log:" >&2
    tail -n 50 "$log_file" >&2 || true
    return 1
  fi
  echo "[eval] vllm ready, scoring $tag"

  python -m src.eval.completion_rate \
    --eval-jsonl "$EVAL_JSONL" \
    --results-dir "$RESULTS_DIR" \
    --models "$tag" \
    --base-url "$BASE_URL" \
    --model-id "web-agent-rl/$tag"
}

run_one "base" ""
run_one "sft" "$SFT_CHECKPOINT"
run_one "grpo" "$GRPO_CHECKPOINT"

echo ""
echo "Scorecard: $RESULTS_DIR/scorecard.md"
cat "$RESULTS_DIR/scorecard.md" 2>/dev/null || true
