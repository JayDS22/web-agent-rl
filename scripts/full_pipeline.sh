#!/usr/bin/env bash
# End-to-end Phase 1 pipeline. Not run in CI; requires 1x A100 40 GB or larger.
#
# Stages:
#   1. download Mind2Web + materialize JSONL
#   2. SFT Qwen2.5-1.5B with LoRA
#   3. GRPO on top of the SFT checkpoint
#   4. serve + score base / SFT / GRPO against held-out, write scorecard
#
# Resumable: each stage short-circuits if its output already exists.

set -euo pipefail
cd "$(dirname "$0")/.."

export WANDB_PROJECT="${WANDB_PROJECT:-web-agent-rl}"
# Default off so batch jobs never hang on a wandb auth prompt.
export WANDB_MODE="${WANDB_MODE:-disabled}"
SEED="${SEED:-42}"

DATA_DIR="data/mind2web"
SFT_DIR="checkpoints/sft"
GRPO_DIR="checkpoints/grpo"
RESULTS_DIR="results"

# ----- 1. data ------------------------------------------------------------
# Short-circuit on test_task.jsonl (the last-written file). A partial
# stage-1 run (train.jsonl materialized but eval not yet carved) will
# re-enter stage 1 and reuse train.jsonl from disk cheaply.
if [ ! -f "$DATA_DIR/test_task.jsonl" ]; then
  echo "=== [1/4] downloading and preprocessing Mind2Web ==="
  python -m src.data.mind2web --out-dir "$DATA_DIR"
else
  echo "=== [1/4] data already prepared at $DATA_DIR; skipping ==="
fi

# ----- 2. SFT ------------------------------------------------------------
# Direct python invocation. Single-GPU, bf16 handled by TrainingArguments.
# `accelerate launch` is not required and introduces its own config-file
# failure modes on first use.
if [ ! -d "$SFT_DIR/final" ]; then
  echo "=== [2/4] SFT ==="
  python -m src.train.sft \
    --train-jsonl "$DATA_DIR/train.jsonl" \
    --output-dir "$SFT_DIR" \
    --seed "$SEED"
else
  echo "=== [2/4] SFT final checkpoint exists; skipping ==="
fi

# ----- 3. GRPO -----------------------------------------------------------
if [ ! -d "$GRPO_DIR/final" ]; then
  echo "=== [3/4] GRPO ==="
  python -m src.train.grpo \
    --sft-checkpoint "$SFT_DIR/final" \
    --train-jsonl "$DATA_DIR/train.jsonl" \
    --output-dir "$GRPO_DIR" \
    --seed "$SEED"
else
  echo "=== [3/4] GRPO final checkpoint exists; skipping ==="
fi

# ----- 4. eval -----------------------------------------------------------
echo "=== [4/4] eval ==="
mkdir -p "$RESULTS_DIR"
bash scripts/run_eval.sh "$SFT_DIR/final" "$GRPO_DIR/final"

echo "=== done ==="
echo "Checkpoints: $SFT_DIR/final, $GRPO_DIR/final"
echo "Scorecard:   $RESULTS_DIR/scorecard.md"
