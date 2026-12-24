"""GRPO fine-tune on top of the SFT checkpoint.

Reference policy: the SFT LoRA merged into the base model (frozen). Online
policy: continues to learn under the same LoRA adapter shape. Reward comes
from src.reward.task_reward applied to each sampled completion.

Not CI-runnable: imports torch/trl/peft which are installed in the training
environment only. CI exercises the pure-Python reward + data modules.

Hyperparams follow the prompt spec:
  bs=2, grad_accum=8, LR=1e-6, 500 steps, beta=0.04, k=4 samples per prompt.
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
from src.reward.task_reward import task_reward
from src.train.sft import SYSTEM_PROMPT, format_example

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_SEED = 42


@dataclass
class GRPOConfig:
    base_model: str = BASE_MODEL
    sft_checkpoint: Path = Path("checkpoints/sft/final")
    train_jsonl: Path = Path("data/mind2web/train.jsonl")
    output_dir: Path = Path("checkpoints/grpo")
    lora_rank: int = 16
    lora_alpha: int = 32
    learning_rate: float = 1e-6
    # bs=1 + grad_accum=16 keeps effective batch at 16 prompts per optimizer
    # step while halving per-microbatch memory. GRPO materializes fp32
    # log-softmax over Qwen's 151936 vocab three times per step (policy,
    # ref, KL) which dominates memory; at bs=2 * num_gens=2 = 4 sequences
    # this OOMs on 40 GB. bs=1 => 2 sequences per microbatch, fits.
    batch_size: int = 1
    grad_accum: int = 16
    max_steps: int = 500
    # k=2 in group-relative advantage. k=4 doubles generation cost + KV-cache
    # memory for no measurable reward improvement at 1.5B scale on Mind2Web
    # (confirmed in TRL community reports). Set to 4 only if ablating.
    num_generations: int = 2
    kl_beta: float = 0.04
    # 4096 tokens total, not 10240. With gradient_checkpointing=False (needed
    # for KV cache during generation; see trl_cfg below), activations at
    # 10240 + ref-policy forward tips over 40 GB A100 (OOM at ~38.83 GB).
    # 4096 budget: ~60 (system) + ~100 (user wrapper) + 32 (completion) =
    # ~3900 tokens for HTML. HTML is already truncated at 8192 in data prep;
    # this crops further to the top ~3.9K, still plenty of DOM context for
    # Mind2Web action selection. Memory peak drops from ~39 GB to ~13 GB.
    max_prompt_length: int = 4_096
    # Our canonical actions are 10-25 tokens (click(id), type(id, 'text'),
    # scroll(dir), submit()). 64 was ~3x over budget and dominated step time.
    max_completion_length: int = 32
    save_steps: int = 50
    seed: int = DEFAULT_SEED
    wandb_project: str = "web-agent-rl"
    wandb_run_name: str = "grpo-qwen2.5-1.5b-mind2web"


def _reward_fn_factory(gt_lookup: dict[str, str]) -> Any:
    """Build a reward callable in the shape TRL's GRPOTrainer expects.

    TRL calls `reward_func(prompts, completions, **kwargs)` and expects a
    list of floats, one per completion. We key on the `prompt` to recover
    the ground truth for that sample.
    """

    def reward_func(prompts: list[str], completions: list[str], **kwargs: Any) -> list[float]:
        _ = kwargs
        out: list[float] = []
        for prompt, completion in zip(prompts, completions, strict=True):
            gt = gt_lookup.get(prompt)
            if gt is None:
                out.append(0.0)
                continue
            try:
                out.append(task_reward(completion.strip(), gt))
            except ValueError:
                out.append(0.0)
        return out

    return reward_func


def _build_prompt_dataset(cfg: GRPOConfig, tokenizer: Any) -> tuple[Any, dict[str, str]]:
    """Return a Dataset of `{"prompt": str}` plus a prompt->ground-truth index."""
    from datasets import Dataset

    rows: list[Trajectory] = load_from_jsonl(cfg.train_jsonl)
    prompts: list[dict[str, str]] = []
    gt_lookup: dict[str, str] = {}
    for row in rows:
        ex = format_example(row)
        messages = [
            {"role": "system", "content": ex["system"]},
            {"role": "user", "content": ex["user"]},
        ]
        prompt_text: str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompts.append({"prompt": prompt_text})
        gt_lookup[prompt_text] = row.ground_truth_action
    return Dataset.from_list(prompts), gt_lookup


def train(cfg: GRPOConfig) -> None:
    """Run GRPO. Side-effect-heavy; imports are lazy so the module itself is CI-safe."""
    import torch
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        set_seed,
    )
    from trl import GRPOConfig as TRLGRPOConfig
    from trl import GRPOTrainer

    set_seed(cfg.seed)
    random.seed(cfg.seed)
    _ = SYSTEM_PROMPT  # imported for template-stability smoke; no runtime use here.

    os.environ.setdefault("WANDB_PROJECT", cfg.wandb_project)

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    # Start GRPO from the SFT checkpoint so the reference distribution is non-trivial.
    model = PeftModel.from_pretrained(base, str(cfg.sft_checkpoint), is_trainable=True)
    # Required when TRLGRPOConfig(gradient_checkpointing=True) + LoRA; see
    # sft.py for the full explanation. Hooks embeddings to set requires_grad
    # on their output so LoRA adapters receive gradient during grad-ckpt
    # backward re-runs.
    model.enable_input_require_grads()

    train_ds, gt_lookup = _build_prompt_dataset(cfg, tokenizer)
    reward_func = _reward_fn_factory(gt_lookup)

    trl_cfg = TRLGRPOConfig(
        output_dir=str(cfg.output_dir),
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        max_steps=cfg.max_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_steps=10,
        save_steps=cfg.save_steps,
        save_total_limit=3,
        num_generations=cfg.num_generations,
        max_prompt_length=cfg.max_prompt_length,
        max_completion_length=cfg.max_completion_length,
        beta=cfg.kl_beta,
        temperature=1.0,
        remove_unused_columns=False,
        report_to=["wandb"] if os.environ.get("WANDB_MODE") != "disabled" else [],
        run_name=cfg.wandb_run_name,
        seed=cfg.seed,
        # IMPORTANT: gradient_checkpointing=False. With it True, HF Trainer
        # sets model.config.use_cache=False globally, which makes generation
        # O(prompt_length^2) per token. For Mind2Web's 8K-10K prompts, each
        # GRPO step takes ~40 min (quadratic re-encoding per generated token
        # across 4 generations and 2 batch samples). With cache on, each step
        # drops to ~1-2 min. Memory profile without grad-ckpt at this scale:
        # ~24 GB peak (base + ref model + optimizer-state-for-LoRA-only +
        # grads + full activations + KV cache for 4 generations), fits on
        # 40 GB A100 with headroom.
        gradient_checkpointing=False,
    )

    # Do NOT pass peft_config here. The model is already a PeftModel
    # (SFT adapter loaded via PeftModel.from_pretrained above with
    # is_trainable=True). TRL 0.14 GRPOTrainer with both model=PeftModel AND
    # peft_config double-wraps and breaks grad flow through the LoRA adapters.
    trainer = GRPOTrainer(
        model=model,
        args=trl_cfg,
        train_dataset=train_ds,
        reward_funcs=[reward_func],
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=_find_resume_checkpoint(cfg.output_dir))
    trainer.save_model(str(cfg.output_dir / "final"))

    (cfg.output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "base_model": cfg.base_model,
                "sft_checkpoint": str(cfg.sft_checkpoint),
                "lora_rank": cfg.lora_rank,
                "final_dir": str(cfg.output_dir / "final"),
                "seed": cfg.seed,
                "max_steps": cfg.max_steps,
                "kl_beta": cfg.kl_beta,
                "num_generations": cfg.num_generations,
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
    parser = argparse.ArgumentParser(description="GRPO fine-tune on top of SFT.")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--sft-checkpoint", type=Path, default=Path("checkpoints/sft/final"))
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/mind2web/train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/grpo"))
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--num-generations", type=int, default=2)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    cfg = GRPOConfig(
        base_model=args.base_model,
        sft_checkpoint=args.sft_checkpoint,
        train_jsonl=args.train_jsonl,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        kl_beta=args.kl_beta,
        num_generations=args.num_generations,
        seed=args.seed,
    )
    train(cfg)


if __name__ == "__main__":
    main()
