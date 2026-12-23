"""CPU-friendly smoke test for the SFT + GRPO + eval pipeline.

This runs the real production training functions against TinyLlama and the
10 fixture trajectories, with precision / device / step-count overrides so
it completes in minutes on a laptop CPU instead of hours on a GPU.

Purpose: catch API drift (TRL GRPOTrainer args, transformers Trainer
kwargs, LoRA target_modules compatibility) before a real GPU run burns
queue time. NOT intended to produce a usable model.

What this smoke caught during initial authoring:
  - TRL 0.11 (originally spec-pinned) had NO GRPOTrainer. GRPO landed
    in TRL 0.14. pyproject.toml was bumped to trl==0.14.* as a result.

Usage:
    source .venv-smoke/bin/activate
    WANDB_MODE=disabled python scripts/cpu_smoke.py
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

TINY_MODEL = "trl-internal-testing/tiny-random-LlamaForCausalLM"
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "mind2web_sample.jsonl"
SMOKE_ROOT = Path("/tmp/web-agent-rl-smoke")
SFT_DIR = SMOKE_ROOT / "sft"
GRPO_DIR = SMOKE_ROOT / "grpo"


def _reset() -> None:
    if SMOKE_ROOT.exists():
        shutil.rmtree(SMOKE_ROOT)
    SMOKE_ROOT.mkdir(parents=True, exist_ok=True)


def smoke_sft() -> None:
    from src.train.sft import SFTConfig, train

    # batch_size=2 (not 1) so the collator pads across heterogeneous-length
    # sequences. This is the path that fires in real training; bs=1 skips
    # padding entirely and masks collator-level bugs.
    cfg = SFTConfig(
        base_model=TINY_MODEL,
        train_jsonl=FIXTURE,
        output_dir=SFT_DIR,
        lora_rank=4,
        lora_alpha=8,
        learning_rate=1e-4,
        batch_size=2,
        grad_accum=1,
        num_epochs=1,
        max_seq_len=512,
        save_steps=50,
        seed=42,
    )
    print(f"[smoke] SFT -> {cfg.output_dir}")
    train(cfg)
    print("[smoke] SFT OK")


def smoke_grpo() -> None:
    from src.train.grpo import GRPOConfig, train

    cfg = GRPOConfig(
        base_model=TINY_MODEL,
        sft_checkpoint=SFT_DIR / "final",
        train_jsonl=FIXTURE,
        output_dir=GRPO_DIR,
        lora_rank=4,
        lora_alpha=8,
        learning_rate=1e-5,
        batch_size=1,
        grad_accum=1,
        max_steps=1,
        num_generations=2,
        kl_beta=0.04,
        max_prompt_length=256,
        max_completion_length=16,
        save_steps=50,
        seed=42,
    )
    print(f"[smoke] GRPO -> {cfg.output_dir}")
    train(cfg)
    print("[smoke] GRPO OK")


def smoke_eval_dry_run() -> None:
    # The eval dry-run path is already exercised by the CI unit tests, but we
    # re-run it here against the real on-disk fixture to keep the smoke
    # end-to-end.
    from src.data.mind2web import load_from_jsonl
    from src.eval.completion_rate import dry_run_pipeline

    rows = load_from_jsonl(FIXTURE)
    report = dry_run_pipeline(rows)
    assert report.exact_match_rate() == 1.0, report.exact_match_rate()
    print(f"[smoke] eval dry-run OK (n={len(report.rows)}, exact=100%)")


def main() -> None:
    _reset()

    # Patch Trainer defaults so bf16/gradient-checkpointing/device_map="auto"
    # don't bite us on CPU. We do this via env var overrides in the test
    # harness path rather than changing production code.
    #
    # transformers.TrainingArguments reads bf16 from the config; we just pass
    # it through our SFTConfig so there's nothing to patch there. But we DO
    # need to override bf16 at construction time for CPU. The cleanest hook
    # is to monkey-patch the Trainer instantiation. Easiest: pre-import and
    # swap the training_args constructor's defaults.
    import transformers

    orig_training_args_init = transformers.TrainingArguments.__init__

    def cpu_safe_init(self: transformers.TrainingArguments, *args: object, **kw: object) -> None:
        kw["bf16"] = False
        kw["fp16"] = False
        kw["use_cpu"] = True
        kw.pop("gradient_checkpointing", None)
        orig_training_args_init(self, *args, **kw)

    transformers.TrainingArguments.__init__ = cpu_safe_init

    # Same for TRL's GRPOConfig, which subclasses TrainingArguments.
    import trl

    orig_grpo_init = trl.GRPOConfig.__init__

    def cpu_safe_grpo_init(self: trl.GRPOConfig, *args: object, **kw: object) -> None:
        kw["bf16"] = False
        kw["fp16"] = False
        kw["use_cpu"] = True
        kw.pop("gradient_checkpointing", None)
        orig_grpo_init(self, *args, **kw)

    trl.GRPOConfig.__init__ = cpu_safe_grpo_init

    # Also override device_map="auto" in the HF model loaders so CPU-only
    # works. Easiest: patch AutoModelForCausalLM.from_pretrained to drop
    # device_map on CPU-only hosts.
    import transformers.models.auto.modeling_auto

    orig_from_pretrained = transformers.AutoModelForCausalLM.from_pretrained

    def cpu_safe_from_pretrained(*args: object, **kw: object) -> object:
        kw.pop("device_map", None)
        kw["torch_dtype"] = None  # let HF pick fp32
        return orig_from_pretrained(*args, **kw)

    transformers.AutoModelForCausalLM.from_pretrained = cpu_safe_from_pretrained

    # The tiny test model has no chat_template. Qwen2.5-Instruct does.
    # Inject a minimal one so apply_chat_template works in the smoke run.
    orig_tok_from_pretrained = transformers.AutoTokenizer.from_pretrained
    tiny_chat_template = (
        "{% for message in messages %}"
        "<|{{ message['role'] }}|>\n{{ message['content'] }}<|end|>\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
    )

    def smoke_tokenizer(*args: object, **kw: object) -> object:
        tok = orig_tok_from_pretrained(*args, **kw)
        if getattr(tok, "chat_template", None) is None:
            tok.chat_template = tiny_chat_template
        return tok

    transformers.AutoTokenizer.from_pretrained = smoke_tokenizer

    smoke_sft()
    smoke_grpo()
    smoke_eval_dry_run()
    print("[smoke] ALL GREEN")


if __name__ == "__main__":
    main()
