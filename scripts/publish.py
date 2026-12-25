"""Merge the GRPO LoRA into base weights and push to the HF Hub.

Prerequisites (one-time, manual):
  huggingface-cli login

Usage:
  python scripts/publish.py \
    --sft checkpoints/sft/final \
    --grpo checkpoints/grpo/final \
    --repo-id JayDS22/qwen2.5-1.5b-mind2web-grpo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_REPO_ID = "JayDS22/qwen2.5-1.5b-mind2web-grpo"


MODEL_CARD_TEMPLATE = """---
library_name: transformers
tags:
  - qwen
  - mind2web
  - web-agent
  - grpo
  - lora
license: apache-2.0
base_model: {base_model}
datasets:
  - osunlp/Mind2Web
---

# {repo_id}

GRPO-trained web-navigation action policy. Fine-tuned from `{base_model}`
on expert trajectories from the Mind2Web dataset, then refined with Group
Relative Policy Optimization against a deterministic action-match reward.

## Intended use

Predict the next web-navigation action given a task, an HTML snapshot, and
an action history. Canonical action grammar:

- `click(ELEMENT_ID)`
- `type(ELEMENT_ID, 'VALUE')`
- `scroll(DIR)`
- `submit()`

Not designed for open-domain chat, code generation, or general reasoning.

## Methodology

1. **SFT** on Mind2Web expert trajectories (LoRA rank=16, lr=5e-5, 3 epochs,
   bf16, per-device batch size 1, gradient accumulation 16 → effective
   batch of 16, max_seq_len=10240).
2. **GRPO** on top of the SFT checkpoint with the deterministic reward
   function below (lr=1e-6, 500 steps, k=2 samples per prompt, KL beta=0.04,
   per-device batch size 1, gradient accumulation 16, max_prompt_length=4096,
   max_completion_length=32, gradient_checkpointing disabled so the KV
   cache is active during generation).

## Reward function

Bounded `[0, 1]`:

| Condition | Reward |
|---|---|
| Predicted action matches ground-truth element AND action-type | 0.6 |
| Action-type correct but element wrong | 0.3 |
| Action is syntactically valid | 0.1 |
| Otherwise | 0.0 |

## Measured results (Mind2Web test_task held-out)

See the scorecard in the training repo: [github.com/JayDS22/web-agent-rl](https://github.com/JayDS22/web-agent-rl).

## Limitations

- Trained on static trajectories, NOT live browser rollouts.
- Reward is a proxy for task completion.
- 1.5B parameters: a Phase 1 small-model artifact.
- No cold-start from human preference.

## Citation

```
@misc{{guwalani_web_agent_rl_2026,
  title = {{web-agent-rl: GRPO-trained action policy on Mind2Web}},
  author = {{Guwalani, Jay}},
  year = {{2026}},
  url = {{https://github.com/JayDS22/web-agent-rl}}
}}
```
"""


def write_model_card(dest_dir: Path, base_model: str, repo_id: str) -> Path:
    card = MODEL_CARD_TEMPLATE.format(base_model=base_model, repo_id=repo_id)
    path = dest_dir / "README.md"
    path.write_text(card)
    return path


def merge_and_save(
    base_model: str,
    sft_dir: Path,
    grpo_dir: Path,
    out_dir: Path,
) -> None:
    """Load base + SFT + GRPO adapters, merge sequentially, save fp16 weights."""
    import torch  # type: ignore[import-not-found]
    from peft import PeftModel  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model)

    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16)
    # Apply SFT adapter first, then GRPO. Each merge collapses the delta into the base weights.
    model = PeftModel.from_pretrained(model, str(sft_dir))
    model = model.merge_and_unload()
    model = PeftModel.from_pretrained(model, str(grpo_dir))
    model = model.merge_and_unload()

    model.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))


def push_to_hub(local_dir: Path, repo_id: str, private: bool) -> None:
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=private)
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Publish Phase 1 (SFT + GRPO) merged weights",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapters and publish to HF Hub.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--sft", type=Path, default=Path("checkpoints/sft/final"))
    parser.add_argument("--grpo", type=Path, default=Path("checkpoints/grpo/final"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/merged"))
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--private", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="skip HF push; just write the merged weights and model card locally",
    )
    args = parser.parse_args()

    print(f"[publish] merging {args.sft} + {args.grpo} into {args.out_dir}")
    merge_and_save(args.base_model, args.sft, args.grpo, args.out_dir)

    card_path = write_model_card(args.out_dir, args.base_model, args.repo_id)
    print(f"[publish] wrote model card -> {card_path}")

    # Carry forward the training manifests for provenance.
    for src in (args.sft / "manifest.json", args.grpo / "manifest.json"):
        if src.exists():
            (args.out_dir / f"provenance-{src.parent.parent.name}.json").write_text(src.read_text())

    (args.out_dir / "publish-metadata.json").write_text(
        json.dumps({"base_model": args.base_model, "repo_id": args.repo_id}, indent=2)
    )

    if args.dry_run:
        print("[publish] --dry-run set; skipping HF Hub push")
        return

    print(f"[publish] pushing to {args.repo_id} (private={args.private})")
    push_to_hub(args.out_dir, args.repo_id, args.private)
    print(f"[publish] done: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
