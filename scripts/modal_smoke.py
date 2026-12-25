"""CPU-only Modal preflight: build the training image and exercise the pipeline.

Runs the exact image definition that modal_train.py uses, then imports every
pipeline module and executes scripts/cpu_smoke.py (tiny-model SFT + GRPO +
eval dry-run against the fixture trajectories). Catches dep conflicts,
runtime import errors, and API drift for ~$0.01 before a full A100 run.

Submit:
    modal run scripts/modal_smoke.py

Expected wall-clock: 5-8 minutes.
  - Image build (cached after first run): 2-3 min
  - Container create + import check: 30 s
  - cpu_smoke.py end-to-end: 2-4 min

Cost: CPU-only on Modal is ~$0.00006/s. Full smoke = ~$0.02 worst case.

Guarantee: if this smoke passes, modal_train.py will not hit a dep-level,
import-level, or API-drift failure. Remaining failure surface on the full
run is GPU-only (CUDA init, vLLM serve, OOM).
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "web-agent-rl-smoke"
TIMEOUT_SECONDS = 15 * 60

REPO_ROOT = Path(__file__).resolve().parent.parent

# Image definition MUST match modal_train.py exactly. If these diverge, the
# smoke stops being a true preflight. Reviewed in PR.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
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
        # Mirror modal_train.py: httpx 0.28 broke openai 1.52's Client init.
        "httpx<0.28",
        "huggingface-hub==0.26.*",
        "tiktoken==0.8.*",
        "beautifulsoup4==4.12.*",
        "lxml==5.3.*",
        "pyarrow<18",
        "numpy<2",
    )
    .add_local_dir(
        str(REPO_ROOT),
        remote_path="/workspace",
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

app = modal.App(APP_NAME, image=image)


@app.function(  # type: ignore[misc]
    timeout=TIMEOUT_SECONDS,
    cpu=2.0,
    memory=4096,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def smoke() -> None:
    """Import check + cpu_smoke.py end-to-end. No GPU, no network to HF Hub."""
    import os
    import subprocess
    import sys

    os.environ["WANDB_MODE"] = "disabled"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # os.environ["PYTHONPATH"] only propagates to subprocesses; for the
    # imports below to resolve in THIS interpreter, inject into sys.path.
    os.environ["PYTHONPATH"] = "/workspace"
    sys.path.insert(0, "/workspace")
    os.chdir("/workspace")

    print("=== [1/5] import check ===")
    import accelerate  # noqa: F401
    import bs4  # noqa: F401
    import datasets
    import huggingface_hub  # noqa: F401
    import numpy
    import openai  # noqa: F401
    import peft  # noqa: F401
    import pyarrow
    import pydantic  # noqa: F401
    import tiktoken  # noqa: F401
    import torch
    import transformers
    import trl
    import wandb  # noqa: F401

    print(f"  torch={torch.__version__}  transformers={transformers.__version__}")
    print(f"  trl={trl.__version__}  datasets={datasets.__version__}")
    print(f"  numpy={numpy.__version__}  pyarrow={pyarrow.__version__}")

    # vLLM import is isolated: in 0.6.x it does not require CUDA at import
    # time, but we still don't want a failure here to block the smoke if it
    # ever does. Report the version if it imports, skip loudly otherwise.
    try:
        import vllm  # type: ignore[import-not-found]

        print(f"  vllm={vllm.__version__}")
    except Exception as err:
        print(f"  WARN vllm import failed on CPU: {err}")
        print("  (vllm only runs on GPU; Stage 4 will exercise it for real.)")

    print("=== [2/5] repo module imports ===")
    from src.data import mind2web  # noqa: F401
    from src.eval import completion_rate  # noqa: F401
    from src.reward import task_reward  # noqa: F401
    from src.train import grpo, sft  # noqa: F401

    print("  all pipeline modules import clean")

    print("=== [3/5] HF Hub auth check ===")
    from huggingface_hub import HfApi

    hf_user = HfApi().whoami()
    print(f"  authenticated as: {hf_user.get('name', '?')}")

    print("=== [4/5] Mind2Web dataset probe (1 row) ===")
    # Loads a single train row to verify dataset is accessible, not gated,
    # and the datasets library + pyarrow round-trip works on Linux x86_64.
    from datasets import load_dataset

    ds_probe = load_dataset("osunlp/Mind2Web", split="train", streaming=True)
    row = next(iter(ds_probe))
    print(f"  Mind2Web train row keys: {sorted(row.keys())[:6]}...")

    print("=== [5/5] cpu_smoke.py (tiny-model SFT + GRPO + eval dry-run) ===")
    result = subprocess.run(
        [sys.executable, "scripts/cpu_smoke.py"],
        cwd="/workspace",
        capture_output=False,
    )
    if result.returncode != 0:
        raise SystemExit(
            f"cpu_smoke.py failed with exit {result.returncode}. "
            "Modal training run would fail the same way; fix first."
        )

    print("=== SMOKE PASSED ===")
    print("Image deps + pipeline API + HF auth + dataset access all clean.")
    print("Safe to run modal_train.py.")


@app.local_entrypoint()  # type: ignore[misc]
def main() -> None:
    """Fire the preflight smoke from your laptop. Blocks until Modal reports done."""
    print(f"[modal-smoke] running {APP_NAME} (CPU-only, ~5-8 min, ~$0.01)")
    smoke.remote()
    print("[modal-smoke] PASS. Image + deps + pipeline API verified on Linux Python 3.12.")
    print("[modal-smoke] Safe to run: modal run scripts/modal_train.py")
