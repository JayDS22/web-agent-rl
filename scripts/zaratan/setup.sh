#!/bin/bash
# One-time Zaratan env setup for web-agent-rl.
#
# Zaratan ships Python 3.10 by default and has no anaconda module.
# This project's pyproject.toml pins requires-python >= 3.11, so we
# install miniforge into user space and build a conda env at Python
# 3.12. Pattern mirrors Jay's InfraRL setup on the same cluster.
#
# Run from the repo root on a Zaratan login node:
#   bash scripts/zaratan/setup.sh
#
# Idempotent: reuses an existing $CONDA_HOME and $ENV_NAME on re-run.
# Prints a one-liner at the end telling you how to activate + submit.

set -euo pipefail

CONDA_HOME="${CONDA_HOME:-$HOME/miniforge3}"
ENV_NAME="${WEBAGENTRL_ENV:-web-agent-rl}"
MINIFORGE_URL="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"

project="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$project"

# ---- 1. miniforge (only if neither conda nor $CONDA_HOME exists) ----
if ! command -v conda >/dev/null 2>&1 && [ ! -d "$CONDA_HOME" ]; then
    echo "[setup] installing miniforge to $CONDA_HOME"
    installer="$HOME/miniforge_installer.sh"
    curl -fsSL -o "$installer" "$MINIFORGE_URL"
    bash "$installer" -b -p "$CONDA_HOME"
    rm -f "$installer"
fi

# shellcheck disable=SC1091
source "$CONDA_HOME/etc/profile.d/conda.sh"

# ---- 2. conda env ----
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "[setup] conda env '$ENV_NAME' already exists, reusing"
else
    echo "[setup] creating conda env '$ENV_NAME' with Python 3.12"
    conda create -n "$ENV_NAME" python=3.12 pip -y
fi

conda activate "$ENV_NAME"

# ---- 3. project install ----
echo "[setup] pip install -e . (resolves torch 2.5, transformers 4.46, trl 0.14, ...)"
pip install --upgrade pip
pip install -e .

# ---- 4. auth sanity (just reports; does NOT install tokens) ----
echo
if python -c 'from huggingface_hub import HfApi; print("HuggingFace user:", HfApi().whoami()["name"])' 2>/dev/null; then
    :
else
    echo "[setup] HuggingFace not authenticated. Run: huggingface-cli login"
fi

if python -c 'import netrc; n = netrc.netrc(); print("wandb entry present" if n.hosts.get("api.wandb.ai") else "")' 2>/dev/null | grep -q "wandb entry present"; then
    echo "wandb credentials found in ~/.netrc"
else
    echo "[setup] wandb not authenticated. Run: wandb login"
fi

# ---- 5. log dir ----
mkdir -p results/logs
echo "[setup] results/logs/ ready for sbatch output"

# ---- 6. what to do next ----
cat <<EOF

[setup] DONE.

Activate this env in every new shell before submitting:
    source $CONDA_HOME/etc/profile.d/conda.sh
    conda activate $ENV_NAME

Then submit training (pass your Zaratan allocation on the CLI):
    sbatch --account=YOUR_ACCOUNT sbatch/train.slurm

Monitor:
    squeue -u \$USER
    tail -f results/logs/web-agent-rl-<jobid>.out
EOF
