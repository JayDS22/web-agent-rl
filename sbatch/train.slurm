#!/bin/bash
# Zaratan HPC Slurm template for the Phase 1 training pipeline.
#
# Zaratan GPU SKUs: a100 = 40 GB VRAM, h100 = 80 GB VRAM.
# Qwen2.5-1.5B + LoRA SFT + TRL GRPO fits in A100 40 GB with the config
# in configs/{sft,grpo}.yaml. Swap --gres to gpu:h100:1 only if GRPO
# generation OOMs at num_generations=4 on 40 GB.
#
# Conventions match the InfraRL Zaratan setup Jay has used before:
#   - submit with --account=sussman-lab-aac (or sussman-lab-cmsc) on the sbatch CLI
#   - pre-existing .venv/ (or activated Conda) does the install, NOT the job
#   - results/logs/ holds Slurm output per convention
#   - no module load; interpreter comes from .venv/bin/python
#
# One-time setup (on the Zaratan login node, from the checkout root):
#   python3 -m venv .venv
#   source .venv/bin/activate
#   pip install -e .
#   huggingface-cli login
#   wandb login
#   mkdir -p results/logs
#
# Submit (every run):
#   sbatch --account=sussman-lab-aac sbatch/train.slurm
#
# Monitor:
#   squeue -u $USER
#   tail -f results/logs/web-agent-rl-<jobid>.out

#SBATCH --job-name=web-agent-rl
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=07:00:00
#SBATCH --output=results/logs/%x-%j.out
#SBATCH --error=results/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Slurm compute allocation required (submit via sbatch, not direct exec)}"

# ---- isolate from login-shell modules (CVMFS site-packages shadow venv otherwise) ----
# Zaratan's `module load python/...` on the login node sets PYTHONPATH to
# CVMFS site-packages, which sbatch inherits. PYTHONPATH wins over the venv
# in sys.path order and shadows pinned deps (e.g. typing_extensions<4.6
# breaks pydantic 2.9). Purge modules and strip PYTHONPATH so the venv is
# the sole source of truth inside the job.
module purge 2>/dev/null || true
unset PYTHONPATH

# ---- env hygiene (matches InfraRL conventions) ----
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export TOKENIZERS_PARALLELISM=false

# ---- scratch cache (Zaratan home has small quota; route HF/wandb to scratch) ----
# Zaratan scratch project dir strips the allocation suffix: slurm account
# `sussman-lab-aac`/`sussman-lab-cmsc` both map to `/scratch/zt1/project/sussman-lab`.
# Override with WEBAGENTRL_SCRATCH_PROJECT when running on a cluster where the
# scratch dir matches the slurm account name 1:1.
scratch_project="${WEBAGENTRL_SCRATCH_PROJECT:-${SLURM_JOB_ACCOUNT%-*}}"
export HF_HOME="/scratch/zt1/project/$scratch_project/user/$USER/hf-cache"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export WANDB_DIR="/scratch/zt1/project/$scratch_project/user/$USER/wandb"
mkdir -p "$HF_HOME" "$WANDB_DIR"

# ---- interpreter selection (InfraRL pattern) ----
project="$(git -C "${SLURM_SUBMIT_DIR:?}" rev-parse --show-toplevel)"
cd "$project"

if [[ -n "${WEBAGENTRL_PYTHON:-}" ]]; then
    interpreter="$WEBAGENTRL_PYTHON"
elif [[ -x "$project/.venv/bin/python" ]]; then
    interpreter="$project/.venv/bin/python"
elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
    interpreter="$CONDA_PREFIX/bin/python"
else
    echo 'ERROR: no interpreter. Create .venv/ or activate a Conda env on the login node first.' >&2
    exit 2
fi
[[ "$interpreter" == /* && -x "$interpreter" ]] || { echo "bad interpreter: $interpreter" >&2; exit 2; }
export PATH="$(dirname "$interpreter"):$PATH"

# ---- node info (useful for post-mortems) ----
echo "job: $SLURM_JOB_ID on $(hostname)"
echo "account: $SLURM_JOB_ACCOUNT"
echo "interpreter: $interpreter"
nvidia-smi
echo "start: $(date -Iseconds)"

# ---- auth sanity (fail fast with a clear message; checked on compute, not login) ----
if ! "$interpreter" -c 'from huggingface_hub import HfApi; HfApi().whoami()' > /dev/null 2>&1; then
    echo 'ERROR: huggingface_hub cannot auth. Run `huggingface-cli login` on the login node first.' >&2
    exit 2
fi

# ---- outbound HTTPS preflight (compute node network can differ from login) ----
if ! "$interpreter" -c 'import urllib.request; urllib.request.urlopen("https://huggingface.co", timeout=15).read(16)' > /dev/null 2>&1; then
    echo 'ERROR: compute node cannot reach https://huggingface.co.' >&2
    echo 'Fix: pre-download the model/dataset on the login node (HF_HOME=... python -c "from huggingface_hub import snapshot_download; snapshot_download(\"Qwen/Qwen2.5-1.5B-Instruct\")") and set HF_HUB_OFFLINE=1 for the job.' >&2
    exit 2
fi

# ---- hardware readiness ----
"$interpreter" -c "import torch; assert torch.cuda.is_available(), 'CUDA not visible'; print(torch.cuda.get_device_name(0), 'VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory/1e9, 1))"

# ---- pipeline env ----
# WANDB_MODE: disabled by default so batch runs never try to auth wandb.ai or
# prompt on stdin. User can force online with `WANDB_MODE=online sbatch ...`.
export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_PROJECT=web-agent-rl
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TRANSFORMERS_VERBOSITY="${TRANSFORMERS_VERBOSITY:-warning}"
echo "wandb_mode: $WANDB_MODE"

bash scripts/full_pipeline.sh

# ---- post ----
echo "end: $(date -Iseconds)"
du -sh "$HF_HOME" "$WANDB_DIR" 2>/dev/null || true
