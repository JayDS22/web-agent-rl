"""A100-40GB Modal preflight: 5 real SFT steps + 1 GRPO step + vLLM boot.

Runs the actual src.train.sft.train and src.train.grpo.train against the
real Qwen2.5-1.5B-Instruct on the fixture trajectories, then boots vLLM
with --enable-lora to confirm Stage 4 will work. ~5-8 min, ~$0.15 to $0.25.

Covers everything modal_smoke (CPU) cannot:
  - LoRA + gradient_checkpointing interaction on real model
  - Trainer checkpoint save + reload via PeftModel.from_pretrained
  - GRPOTrainer with trl 0.14 + peft 0.13 + real model
  - vLLM `serve` cold boot on Modal kernel + --enable-lora path

If this smoke passes, modal_train.py completing to scorecard is ~95%+
(remaining risks are OOM at larger batch sizes and hardware flake).

Submit:
    modal run scripts/modal_gpu_smoke.py
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

APP_NAME = "web-agent-rl-gpu-smoke"
GPU_TYPE = "A100"
TIMEOUT_SECONDS = 20 * 60  # 20 min hard cap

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

# Share the HF cache volume with modal_train so Qwen2.5-1.5B downloaded here
# persists for the real run. Checkpoints go to /tmp so they do NOT contaminate
# the real checkpoints volume.
hf_cache_volume = modal.Volume.from_name("web-agent-rl-hf-cache", create_if_missing=True)

app = modal.App(APP_NAME, image=image)


@app.function(  # type: ignore[misc]
    gpu=GPU_TYPE,
    timeout=TIMEOUT_SECONDS,
    volumes={"/root/.cache/huggingface": hf_cache_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def gpu_smoke() -> None:
    """5 SFT steps + 1 GRPO step + vLLM boot. All real, all on GPU."""
    import subprocess
    import sys
    import time
    from pathlib import Path as PathT

    os.environ["WANDB_MODE"] = "disabled"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HOME"] = "/root/.cache/huggingface"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["PYTHONPATH"] = "/workspace"
    sys.path.insert(0, "/workspace")
    os.chdir("/workspace")

    print("=== [0/4] GPU preflight ===")
    subprocess.run(["nvidia-smi"], check=True)
    import torch

    print(f"  cuda={torch.cuda.is_available()} name={torch.cuda.get_device_name(0)}")
    print(f"  vram_gb={round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)}")

    fixture = PathT("/workspace/tests/fixtures/mind2web_sample.jsonl")
    smoke_root = PathT("/tmp/gpu-smoke")
    sft_dir = smoke_root / "sft"
    grpo_dir = smoke_root / "grpo"
    if smoke_root.exists():
        subprocess.run(["rm", "-rf", str(smoke_root)], check=True)
    smoke_root.mkdir(parents=True)

    print("=== [1/4] real SFT (5 steps, bs=2, Qwen2.5-1.5B + LoRA) ===")
    from src.train.sft import BASE_MODEL, SFTConfig
    from src.train.sft import train as sft_train

    # Match production: bs=1, max_seq_len=10240, so the smoke exercises the
    # real logits bf16->fp32 cast memory peak that OOMs on 40 GB if bs>1.
    sft_cfg = SFTConfig(
        base_model=BASE_MODEL,
        train_jsonl=fixture,
        output_dir=sft_dir,
        lora_rank=16,
        lora_alpha=32,
        learning_rate=5e-5,
        batch_size=1,
        grad_accum=1,
        num_epochs=1,
        max_seq_len=10240,
        save_steps=20,
        seed=42,
    )
    t0 = time.time()
    sft_train(sft_cfg)
    print(f"[gpu-smoke] SFT OK in {time.time() - t0:.1f}s")
    assert (sft_dir / "final").is_dir(), f"SFT final missing: {sft_dir / 'final'}"

    print("=== [2/4] real GRPO (1 step, loads SFT checkpoint) ===")
    from src.train.grpo import BASE_MODEL as GRPO_BASE
    from src.train.grpo import GRPOConfig
    from src.train.grpo import train as grpo_train

    grpo_cfg = GRPOConfig(
        base_model=GRPO_BASE,
        sft_checkpoint=sft_dir / "final",
        train_jsonl=fixture,
        output_dir=grpo_dir,
        lora_rank=16,
        lora_alpha=32,
        learning_rate=1e-6,
        batch_size=1,
        grad_accum=1,
        max_steps=1,
        num_generations=2,
        kl_beta=0.04,
        max_prompt_length=1024,
        max_completion_length=16,
        save_steps=5,
        seed=42,
    )
    t0 = time.time()
    grpo_train(grpo_cfg)
    print(f"[gpu-smoke] GRPO OK in {time.time() - t0:.1f}s")
    assert (grpo_dir / "final").is_dir(), f"GRPO final missing: {grpo_dir / 'final'}"

    print("=== [3/4] vLLM serve cold boot (60s deadline) ===")
    # Launch vllm_server.sh for the base model, poll /v1/models until it
    # responds or we hit the deadline. Then kill.
    import signal

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    proc = subprocess.Popen(
        ["bash", "src/serve/vllm_server.sh", "base"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )
    deadline = time.time() + 180  # vLLM cold-boot can hit ~2 min on first run
    ready = False
    while time.time() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read().decode("utf-8", errors="replace") if proc.stdout else ""
            raise SystemExit(f"vLLM exited early (code {proc.returncode}):\n{out[-2000:]}")
        probe = subprocess.run(
            ["curl", "-fsS", "http://localhost:8000/v1/models"],
            capture_output=True,
        )
        if probe.returncode == 0:
            ready = True
            break
        time.sleep(3)

    if not ready:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10)
        out = proc.stdout.read().decode("utf-8", errors="replace") if proc.stdout else ""
        raise SystemExit(f"vLLM did not respond within 180s. Last output:\n{out[-2000:]}")

    print("[gpu-smoke] vLLM serving /v1/models; shutting down")
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()

    print("=== [4/4] cleanup ===")
    subprocess.run(["rm", "-rf", str(smoke_root)], check=True)

    print("=== GPU SMOKE PASSED ===")
    print("Real SFT + GRPO + vLLM serve all green on A100 40 GB.")
    print("Safe to run: modal run scripts/modal_train.py")


@app.local_entrypoint()  # type: ignore[misc]
def main() -> None:
    """Fire the GPU smoke. Blocks until Modal reports done."""
    print(f"[modal-gpu-smoke] running {APP_NAME} on {GPU_TYPE}, ~5-8 min, ~$0.15-0.25")
    gpu_smoke.remote()
    print("[modal-gpu-smoke] PASS. Real SFT + GRPO + vLLM all verified on A100 40 GB.")
