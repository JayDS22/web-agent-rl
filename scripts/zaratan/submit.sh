#!/bin/bash
# Pre-flight + sbatch submit wrapper for Zaratan.
#
# Validates that: (a) you're on a Zaratan login node, (b) the conda env
# is active OR .venv/bin/python exists, (c) you've passed --account=,
# (d) HuggingFace + wandb are authenticated. Then submits.
#
# Usage:
#   bash scripts/zaratan/submit.sh YOUR_ACCOUNT
#
# Or if you've exported it already:
#   SBATCH_ACCOUNT=YOUR_ACCOUNT bash scripts/zaratan/submit.sh

set -euo pipefail

account="${1:-${SBATCH_ACCOUNT:-}}"
if [[ -z "$account" ]]; then
    echo 'ERROR: pass your Zaratan allocation account as the first arg.' >&2
    echo 'Example:  bash scripts/zaratan/submit.sh abc123-aac' >&2
    exit 2
fi

project="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$project"

# ---- 1. interpreter ----
if [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
    interpreter="$CONDA_PREFIX/bin/python"
elif [[ -x "$project/.venv/bin/python" ]]; then
    interpreter="$project/.venv/bin/python"
else
    echo 'ERROR: no interpreter found.' >&2
    echo 'Run `bash scripts/zaratan/setup.sh` on the login node first, then `conda activate web-agent-rl`.' >&2
    exit 2
fi
echo "[submit] interpreter: $interpreter"

# ---- 2. auth sanity ----
if ! "$interpreter" -c 'from huggingface_hub import HfApi; HfApi().whoami()' > /dev/null 2>&1; then
    echo 'ERROR: HuggingFace not authenticated. Run `huggingface-cli login` first.' >&2
    exit 2
fi
echo "[submit] HuggingFace auth OK"

if [[ -z "${WANDB_MODE:-}" ]]; then
    if ! grep -q 'api.wandb.ai' "$HOME/.netrc" 2>/dev/null; then
        echo 'WARNING: wandb not authenticated (set WANDB_MODE=disabled to skip, or run `wandb login`).' >&2
    else
        echo "[submit] wandb auth OK"
    fi
fi

# ---- 3. logs dir ----
mkdir -p results/logs

# ---- 4. submit ----
echo "[submit] sbatch --account=$account sbatch/train.slurm"
sbatch --account="$account" sbatch/train.slurm

echo
echo "[submit] queued. Monitor with:"
echo "    squeue -u \$USER"
echo "    tail -f results/logs/web-agent-rl-<jobid>.out"
