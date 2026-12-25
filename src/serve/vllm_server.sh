#!/usr/bin/env bash
# Spin up a vLLM OpenAI-compatible server for one of {base, sft, grpo}.
#
# Usage:
#   bash src/serve/vllm_server.sh base
#   bash src/serve/vllm_server.sh sft   checkpoints/sft/final
#   bash src/serve/vllm_server.sh grpo  checkpoints/grpo/final
#
# The caller is responsible for killing the server when done (`kill %1`).

set -euo pipefail

MODEL_TAG="${1:-base}"
LORA_PATH="${2:-}"

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"

#
# Naming convention (fixed after Phase 1 run returned identical base/sft/grpo
# scores; vllm was resolving web-agent-rl/sft to the base served-model-name,
# never hitting the registered LoRA):
#   --served-model-name is ALWAYS web-agent-rl/base.
#   --lora-modules registers the LoRA under web-agent-rl/<tag> for sft/grpo.
# The eval client's --model-id web-agent-rl/<tag> then routes correctly:
#   base -> base model under served-model-name
#   sft  -> SFT LoRA on top of base
#   grpo -> GRPO LoRA on top of base
SERVED_ID="web-agent-rl/base"
case "$MODEL_TAG" in
  base)
    EXTRA_ARGS=()
    ;;
  sft|grpo)
    if [ -z "$LORA_PATH" ]; then
      echo "ERROR: $MODEL_TAG requires a LoRA checkpoint path as the second argument." >&2
      exit 2
    fi
    EXTRA_ARGS=(--enable-lora --lora-modules "web-agent-rl/$MODEL_TAG=$LORA_PATH")
    ;;
  *)
    echo "ERROR: unknown MODEL_TAG '$MODEL_TAG' (expected base|sft|grpo)" >&2
    exit 2
    ;;
esac

echo "[vllm] starting $SERVED_ID on $HOST:$PORT"
echo "[vllm] base=$BASE_MODEL lora=$LORA_PATH"

exec vllm serve "$BASE_MODEL" \
  --served-model-name "$SERVED_ID" \
  --host "$HOST" \
  --port "$PORT" \
  --enable-prefix-caching \
  --max-model-len 8192 \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  "${EXTRA_ARGS[@]}"
