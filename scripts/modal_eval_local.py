"""Stage 4 fallback runner on Modal: peft + transformers eval, no vLLM.

Submit this if the vLLM-based run_eval.sh path has failed and the SFT/GRPO
checkpoints are already on the web-agent-rl-checkpoints volume. Loads the
base model once, attaches both LoRA adapters as named adapters, and scores
all 500 held-out rows per tag via a single GPU container. Writes scorecard
to web-agent-rl-results volume in the same format as the vLLM path.

Submit:
    modal run --detach scripts/modal_eval_local.py

Expected wall-clock: ~30-45 min on A100 40 GB (greedy decoding, 500 rows x
3 models x ~2 s/row = ~50 min worst case).
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

APP_NAME = "web-agent-rl-eval-local"
GPU_TYPE = "A100"
TIMEOUT_SECONDS = 2 * 60 * 60  # 2 h hard cap

REPO_ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install(
        "torch==2.5.*",
        "transformers==4.46.*",
        "peft==0.13.*",
        "datasets==3.0.*",
        "accelerate==1.0.*",
        "pydantic==2.9.*",
        "openai==1.52.*",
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

# Mount the same volumes modal_train uses so this picks up the existing
# SFT + GRPO checkpoints and writes the scorecard into the same results path.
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
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def eval_local() -> None:
    import subprocess
    import sys

    os.environ["WANDB_MODE"] = "disabled"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # Modal's log capture block-buffers stdout; without this, print()
    # output does not appear until the buffer fills or the script exits.
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["HF_HOME"] = "/root/.cache/huggingface"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["PYTHONPATH"] = "/workspace"
    sys.path.insert(0, "/workspace")
    os.chdir("/workspace")

    print("=== eval_local (peft + transformers, no vLLM) ===")
    subprocess.run(["nvidia-smi"], check=True)

    # Short-circuit sanity checks before loading the model.
    required = [
        Path("/workspace/data/mind2web/test_task.jsonl"),
        Path("/workspace/checkpoints/sft/final"),
        Path("/workspace/checkpoints/grpo/final"),
    ]
    for p in required:
        if not p.exists():
            raise SystemExit(f"ERROR: required artifact missing on volume: {p}")
    print("[eval-local] required artifacts present")

    subprocess.run(
        [
            sys.executable,
            "scripts/eval_local.py",
            "--eval-jsonl",
            "/workspace/data/mind2web/test_task.jsonl",
            "--sft-checkpoint",
            "/workspace/checkpoints/sft/final",
            "--grpo-checkpoint",
            "/workspace/checkpoints/grpo/final",
            "--results-dir",
            "/workspace/results",
        ],
        check=True,
    )


@app.local_entrypoint()  # type: ignore[misc]
def main() -> None:
    print(
        f"[modal-eval-local] spawning {APP_NAME} on {GPU_TYPE}, timeout {TIMEOUT_SECONDS // 60} min"
    )
    call = eval_local.spawn()
    print(f"[modal-eval-local] function call id: {call.object_id}")
    print(f"[modal-eval-local] monitor at https://modal.com/apps/{APP_NAME}")
    print("[modal-eval-local] IMPORTANT: run with --detach so the terminal can close.")
    print("[modal-eval-local] After completion, retrieve scorecard with:")
    print("  modal volume get web-agent-rl-results scorecard.md ./results/scorecard.md")
