# Zaratan runbook

UMD Zaratan HPC setup + submit flow for the Phase 1 training pipeline.
Zaratan ships Python 3.10 by default and has no anaconda module, so the
convention is user-space miniforge + a conda env at Python 3.12. Pattern
mirrors Jay's InfraRL setup on the same cluster.

## One-time setup

```bash
# 1. From your laptop, SSH to Zaratan (Duo push required)
ssh YOUR_UMD_ID@login.zaratan.umd.edu

# 2. Clone the repo onto Zaratan
git clone https://github.com/JayDS22/web-agent-rl.git
cd web-agent-rl

# 3. Install miniforge + conda env + project deps (idempotent)
bash scripts/zaratan/setup.sh

# 4. Authenticate HuggingFace (needed for Qwen2.5-1.5B + Mind2Web pulls)
huggingface-cli login

# 5. Authenticate wandb (skip with WANDB_MODE=disabled if you prefer)
wandb login
```

That installs miniforge into `~/miniforge3`, creates a conda env called
`web-agent-rl` at Python 3.12, and runs `pip install -e .` which pulls
torch 2.5, transformers 4.46, trl 0.14, peft 0.13, vllm 0.6, datasets 3.0,
accelerate 1.0, wandb 0.18, and the rest.

Expected wall-clock on the login node: ~10-15 min (mostly torch + vllm
download).

## Every submit

Activate the env in each fresh shell, then submit:

```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate web-agent-rl

# Pass your Zaratan allocation on the CLI (InfraRL convention)
bash scripts/zaratan/submit.sh YOUR_ACCOUNT
```

`submit.sh` validates the interpreter + auth before calling `sbatch`, so
you get a clear error on the login node instead of a cryptic failure
inside a 7-hour compute job.

Direct sbatch (bypassing the preflight) still works:

```bash
sbatch --account=YOUR_ACCOUNT sbatch/train.slurm
```

## Monitor

```bash
squeue -u $USER
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,AllocTRES
tail -f results/logs/web-agent-rl-<jobid>.out
```

Expected wall-clock on 1x A100 80 GB: 5-7 hours total (SFT 1.5-2.5h,
GRPO 2.5-3.5h, eval 30 min).

## What the job does

1. Downloads Mind2Web + materializes train/test JSONLs under `data/mind2web/`
2. SFT Qwen2.5-1.5B with LoRA (output: `checkpoints/sft/final/`)
3. GRPO on top of SFT (output: `checkpoints/grpo/final/`)
4. The script stops after training; eval is a separate step that needs
   `vllm serve` spun up per checkpoint (see main README quick start).

Each stage short-circuits if its output already exists, so a failed run
can be resumed by resubmitting.

## When it finishes

```bash
# Inspect the artifacts
ls checkpoints/sft/final/ checkpoints/grpo/final/

# On the login node (or a short compute allocation), run eval per model
bash src/serve/vllm_server.sh base     &
python -m src.eval.completion_rate --models base
# repeat for sft + grpo

# Package + push to HuggingFace Hub
python scripts/publish.py --dry-run   # inspect first
python scripts/publish.py             # push for real
```

## Troubleshooting

- **`CUDA not visible` in the Slurm log** means the gpu partition request
  didn't land you a GPU node. Check `scontrol show job <jobid>` for the
  assigned node and partition.
- **`huggingface_hub cannot auth`** means the login-node token didn't
  propagate to the compute node. Zaratan jobs inherit `$HOME/.cache/huggingface`
  so re-run `huggingface-cli login` from the login node and resubmit.
- **`No space left on device` during model download** means HF cache went
  to home instead of scratch. The sbatch routes `HF_HOME` to
  `/scratch/zt1/project/$SLURM_JOB_ACCOUNT/user/$USER/hf-cache`. Verify
  that path exists and you have write permission.
- **Job stuck in PD (pending) for long** means your QoS doesn't allow
  the requested resources. Check `sinfo -p gpu` for available A100 nodes
  and your `--qos=` eligibility.
