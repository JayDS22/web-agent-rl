"""Supervised fine-tune of Qwen2.5-1.5B on Mind2Web expert trajectories.

Not CI-runnable: imports torch/transformers/peft which are installed in the
training environment only. CI exercises the pure-Python data + reward modules.

Resumable: checkpoints every 50 steps under checkpoints/sft/. Deterministic
given --seed. Pair with configs/sft.yaml for hyperparams (CLI overrides YAML).
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.data.mind2web import Trajectory, load_from_jsonl

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_SEED = 42

# Prompt template; keep aligned with GRPO + eval so trained-vs-served prefixes match.
SYSTEM_PROMPT = (
    "You are a web navigation agent. Given the task, the current HTML, and prior actions, "
    "output EXACTLY ONE next action in canonical form: click(id), type(id, 'text'), "
    "scroll(dir), or submit(). No explanation."
)


@dataclass
class SFTConfig:
    base_model: str = BASE_MODEL
    train_jsonl: Path = Path("data/mind2web/train.jsonl")
    output_dir: Path = Path("checkpoints/sft")
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 5e-5
    # bs=1 + grad_accum=16 keeps effective batch at 16 while bounding peak
    # VRAM to model+opt+single-sample logits (<28 GB on 40 GB A100). bs>1
    # with Qwen2.5-1.5B vocab=151936 and max_seq_len=10240 tips over on a
    # 40 GB A100 when loss_utils.py promotes logits bf16->fp32 for the loss.
    batch_size: int = 1
    grad_accum: int = 16
    num_epochs: int = 3
    max_seq_len: int = 10_240  # HTML_TOKEN_LIMIT + prompt overhead
    save_steps: int = 50
    warmup_ratio: float = 0.03
    seed: int = DEFAULT_SEED
    wandb_project: str = "web-agent-rl"
    wandb_run_name: str = "sft-qwen2.5-1.5b-mind2web"


def format_example(row: Trajectory) -> dict[str, str]:
    """Render a Trajectory into the chat-template format Qwen2.5-Instruct expects."""
    history_str = (
        "Prior actions:\n" + "\n".join(f"  {i + 1}. {a}" for i, a in enumerate(row.action_history))
        if row.action_history
        else "Prior actions: (none)"
    )
    user_content = f"Task: {row.task_description}\n\n{history_str}\n\nHTML:\n{row.html}"
    return {
        "system": SYSTEM_PROMPT,
        "user": user_content,
        "assistant": row.ground_truth_action,
    }


def _build_dataset(cfg: SFTConfig, tokenizer: Any) -> Any:
    from datasets import Dataset

    rows = load_from_jsonl(cfg.train_jsonl)
    examples = [format_example(r) for r in rows]

    def tokenize(example: dict[str, str]) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": example["system"]},
            {"role": "user", "content": example["user"]},
            {"role": "assistant", "content": example["assistant"]},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        ids = tokenizer(text, truncation=True, max_length=cfg.max_seq_len)
        # Do NOT set ids["labels"] here. DataCollatorForLanguageModeling(mlm=False)
        # clones input_ids as labels after padding and masks pad positions to -100.
        # Pre-populating `labels` sends unpadded list-of-ints through tokenizer.pad()
        # which does not pad custom keys, breaking on the first multi-example batch
        # with sequences of different lengths.
        return dict(ids)

    ds = Dataset.from_list(examples).map(tokenize, remove_columns=["system", "user", "assistant"])
    return ds


def train(cfg: SFTConfig) -> None:
    """Run SFT. Side-effect-heavy; imports are lazy so the module itself is CI-safe."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(cfg.seed)
    random.seed(cfg.seed)

    os.environ.setdefault("WANDB_PROJECT", cfg.wandb_project)

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.config.use_cache = False

    lora = LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    # Required when TrainingArguments(gradient_checkpointing=True) + LoRA.
    # Grad-ckpt re-runs the forward pass during backward to reconstruct the
    # autograd graph; it needs inputs with requires_grad=True. The frozen
    # base's embeddings do not have it, so LoRA adapters get no gradient.
    # This hook sets requires_grad on the embedding output.
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    train_ds = _build_dataset(cfg, tokenizer)

    args = TrainingArguments(
        output_dir=str(cfg.output_dir),
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        num_train_epochs=cfg.num_epochs,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=cfg.warmup_ratio,
        bf16=True,
        logging_steps=10,
        save_steps=cfg.save_steps,
        save_total_limit=3,
        report_to=["wandb"] if os.environ.get("WANDB_MODE") != "disabled" else [],
        run_name=cfg.wandb_run_name,
        seed=cfg.seed,
        gradient_checkpointing=True,
        remove_unused_columns=False,
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, data_collator=collator)
    trainer.train(resume_from_checkpoint=_find_resume_checkpoint(cfg.output_dir))
    trainer.save_model(str(cfg.output_dir / "final"))

    # Drop a tiny manifest for downstream scripts to pick up without rescanning.
    (cfg.output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "base_model": cfg.base_model,
                "lora_rank": cfg.lora_rank,
                "final_dir": str(cfg.output_dir / "final"),
                "seed": cfg.seed,
            },
            indent=2,
        )
    )


def _find_resume_checkpoint(output_dir: Path) -> str | None:
    if not output_dir.exists():
        return None
    checkpoints = sorted(output_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return str(checkpoints[-1]) if checkpoints else None


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT Qwen2.5-1.5B on Mind2Web.")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/mind2web/train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/sft"))
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    # Defaults mirror SFTConfig so CLI and dataclass stay in sync. Kept
    # overrideable via flags; see SFTConfig for the memory-budget rationale.
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--num-epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    cfg = SFTConfig(
        base_model=args.base_model,
        train_jsonl=args.train_jsonl,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        num_epochs=args.num_epochs,
        seed=args.seed,
    )
    train(cfg)


if __name__ == "__main__":
    main()
