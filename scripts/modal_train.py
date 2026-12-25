"""Modal cloud-GPU wrapper for the Phase 1 training pipeline.

Primary launcher for the Phase 1 run (Zaratan access requires SU spend
from a PI allocation, which is not available). Runs the hardened
scripts/full_pipeline.sh on a Modal A100 40 GB (same SKU we verified on
Zaratan gpu-b9-1).

Prerequisites (one-time, local):
    pip install modal
    modal token new
    modal secret create huggingface-secret HF_TOKEN=<your hf token>
    # wandb-secret is optional (pipeline defaults to WANDB_MODE=disabled)

Submit:
    modal run scripts/modal_train.py

Cost estimate: A100 40 GB on Modal is ~$1.78/hr. Phase 1 wall-clock
is 5-7 hours, so expect ~$10-12 total. Covered twice over by Modal's
$30/month free credit. Checkpoints + results persist across runs via a
Modal volume so a preempted run can resume.

Design notes:
  - Uses a Modal Volume for the HF model cache + checkpoints + data
    + results. Avoids re-downloading Qwen2.5-1.5B and the Mind2Web
    dataset on every run.
  - Image pins match pyproject.toml exactly so the container boots
    with the same torch/transformers/trl/peft as a Zaratan run.
  - Delegates all pipeline logic to scripts/full_pipeline.sh (same
    entry point Zaratan uses). The Modal function is a thin wrapper
    for compute allocation + volume mounting + env hygiene.
  - Streams stdout live via the Modal web UI; download final artifacts
    with `modal volume get web-agent-rl-results / ./results`.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

APP_NAME = "web-agent-rl"
# A100 40 GB matches the config validated on Zaratan gpu-a100. Modal also
# supports "A100-80GB" and "H100" but those cost 2-3x more and give no
# measurable benefit for Qwen2.5-1.5B + LoRA SFT + GRPO at num_generations=4.
GPU_TYPE = "A100"
TIMEOUT_SECONDS = 14 * 60 * 60  # 14h cap. Observed ~22s/step on A100-40GB
# => SFT ~7.5h (1224 steps), GRPO ~2-3h (500 steps), eval ~30 min. Total
# projection ~10-11h with buffer. Previous 8h was too tight, confirmed by
# overnight run cancel at step 161/1224 after 1h (JWT-expiry side issue).

REPO_ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential", "curl")
    .pip_install(
        "torch==2.5.*",
        "transformers==4.46.*",
        "trl==0.14.*",
        "peft==0.13.*",
        "datasets==3.0.*",
        "accelerate==1.0.*",
        "vllm==0.6.*",
        "wandb==0.18.*",
        "pydantic==2.9.*",
        "openai==1.52.*",
        # httpx 0.28 removed the `proxies` kwarg; openai 1.52 still passes it.
        # Pin <0.28 to prevent `Client.__init__() got an unexpected keyword
        # argument 'proxies'` at VLLMClient init time in Stage 4 eval.
        "httpx<0.28",
        "huggingface-hub==0.26.*",
        "tiktoken==0.8.*",
        "beautifulsoup4==4.12.*",
        "lxml==5.3.*",
        # vllm 0.6 pins numpy<2.0; pyarrow>=18 requires numpy>=2.0. Pin
        # pyarrow to the last 1.x-numpy-compatible line to let datasets 3.0
        # import cleanly. Fixed in vllm 0.7+ but that's a larger rev bump.
        "pyarrow<18",
        "numpy<2",
    )
    .add_local_dir(
        str(REPO_ROOT),
        remote_path="/workspace",
        # Exclude dirs that get mounted as Modal volumes (Modal refuses to
        # mount over non-empty paths; the repo ships .gitkeep placeholders).
        # Also skip local-only state and heavy caches.
        ignore=[
            ".venv*",
            "__pycache__",
            "*.pyc",
            ".git",
            "data",
            "checkpoints",
            "results",
        ],
    )
)

# Three separate volumes because Modal rejects the same Volume mounted at
# multiple paths on one function. Splitting is also cleaner for `modal volume
# get`: pull checkpoints, results, or data independently.
data_volume = modal.Volume.from_name("web-agent-rl-data", create_if_missing=True)
checkpoints_volume = modal.Volume.from_name("web-agent-rl-checkpoints", create_if_missing=True)
results_volume = modal.Volume.from_name("web-agent-rl-results", create_if_missing=True)
hf_cache_volume = modal.Volume.from_name("web-agent-rl-hf-cache", create_if_missing=True)

app = modal.App(APP_NAME, image=image)


@app.function(  # type: ignore[misc]
    gpu=GPU_TYPE,
    timeout=TIMEOUT_SECONDS,
    volumes={
        "/root/.cache/huggingface": hf_cache_volume,
        "/workspace/data": data_volume,
        "/workspace/checkpoints": checkpoints_volume,
        "/workspace/results": results_volume,
    },
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
    ],
)
def train_pipeline() -> None:
    """Run the full SFT -> GRPO -> eval pipeline on a single A100 40 GB."""
    import subprocess

    # Env hygiene matches the Zaratan slurm script so both launchers
    # produce identical pipeline behavior.
    os.environ["WANDB_PROJECT"] = "web-agent-rl"
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # Modal log capture block-buffers stdout; this forces print() to flush.
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["HF_HOME"] = "/root/.cache/huggingface"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TRANSFORMERS_VERBOSITY"] = os.environ.get("TRANSFORMERS_VERBOSITY", "warning")
    # PYTHONPATH so `python -m src.train.sft` resolves without pip install -e.
    os.environ["PYTHONPATH"] = "/workspace"

    # Verify GPU is actually visible before kicking off a 5h job.
    subprocess.run(["nvidia-smi"], check=True, cwd="/workspace")
    subprocess.run(
        [
            "python",
            "-c",
            "import torch; print('cuda:', torch.cuda.is_available(), "
            "'name:', torch.cuda.get_device_name(0), "
            "'vram_gb:', round(torch.cuda.get_device_properties(0).total_memory/1e9, 1))",
        ],
        check=True,
        cwd="/workspace",
    )

    # Run the same pipeline Zaratan uses. The volume mounts above mean
    # HF cache + checkpoints + results persist across invocations.
    subprocess.run(["bash", "scripts/full_pipeline.sh"], check=True, cwd="/workspace")


@app.local_entrypoint()
def main() -> None:
    """Spawn the training job asynchronously. REQUIRES `--detach` on the CLI.

        modal run --detach scripts/modal_train.py

    Why both `.spawn()` AND `--detach`:
      - `.spawn()` decouples the input from the caller's auth session, so a
        JWT expiry mid-training does not cancel the input.
      - `--detach` keeps the App alive after the local entrypoint exits;
        without it, Modal stops the App on local exit and cancels any
        spawned-but-not-yet-complete functions.

    Running without `--detach` will submit the function then immediately
    stop the App (local entrypoint exits in ~5s). Running `.remote()` with
    `--detach` kept the App alive but tied input lifecycle to caller auth.
    Only `.spawn()` + `--detach` gives true fire-and-forget.
    """
    print(f"[modal] spawning {APP_NAME} on {GPU_TYPE}, timeout {TIMEOUT_SECONDS // 3600}h")
    call = train_pipeline.spawn()
    print(f"[modal] function call id: {call.object_id}")
    print(f"[modal] monitor at https://modal.com/apps/{APP_NAME}")
    print("[modal] IMPORTANT: this only runs long-term if you launched with --detach.")
    print("[modal] If you did, close terminal now; job continues on Modal.")
    print("[modal] After completion, retrieve artifacts with:")
    print("  modal volume get web-agent-rl-results / ./results")
    print("  modal volume get web-agent-rl-checkpoints / ./checkpoints")
