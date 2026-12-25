"""Stage 4 fallback: eval base/SFT/GRPO without vLLM.

Loads the base model once, attaches the SFT + GRPO LoRA adapters as named
adapters, and iterates each tag via peft's adapter-swap API. Scoring
uses transformers.generate directly against the local model. Slower per
request than vLLM (~2 s vs ~0.5 s) but cuts out the whole vLLM LoRA-
serving surface that burned several hours on Phase 1.

Produces the same results/scorecard.md format as the vLLM path so
downstream publish/writeup scripts do not need to change.

Usage (inside a GPU container):
    python scripts/eval_local.py \
        --eval-jsonl data/mind2web/test_task.jsonl \
        --sft-checkpoint checkpoints/sft/final \
        --grpo-checkpoint checkpoints/grpo/final \
        --results-dir results

For smoke / debugging with fewer rows:
    python scripts/eval_local.py --limit 20 ...
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from src.data.mind2web import Trajectory, load_from_jsonl
from src.eval.completion_rate import (
    EvalRow,
    ModelReport,
    render_messages,
    write_per_model_json,
    write_scorecard,
)
from src.reward.task_reward import task_reward


def _load_base(base_model: str) -> tuple[Any, Any]:
    """Load base model + tokenizer onto GPU in bf16."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    return model, tokenizer


def _predict(
    model: Any, tokenizer: Any, messages: list[dict[str, str]], max_new_tokens: int
) -> str:
    """Greedy-decode a single completion. Mirrors the vLLM eval client semantics
    (temperature=0.0, max_tokens=64 from VLLMClient)."""
    import torch

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=10240).to(
        model.device
    )
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = out[0][inputs["input_ids"].shape[1] :]
    decoded: str = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return decoded.strip()


def _score(
    model: Any,
    tokenizer: Any,
    trajectories: list[Trajectory],
    tag: str,
    max_new_tokens: int,
) -> ModelReport:
    report = ModelReport(model_tag=tag)
    for i, row in enumerate(trajectories):
        if i % 50 == 0:
            print(f"[eval-local]   {tag}: {i}/{len(trajectories)}")
        messages = render_messages(row)
        try:
            prediction = _predict(model, tokenizer, messages, max_new_tokens)
        except Exception as err:
            prediction = f"__inference_error__: {err}"
        try:
            reward = task_reward(prediction, row.ground_truth_action)
        except ValueError:
            reward = 0.0
        report.rows.append(
            EvalRow(
                task_id=row.task_id,
                step_index=row.step_index,
                prompt=row.task_description[:120],
                ground_truth=row.ground_truth_action,
                prediction=prediction,
                reward=reward,
            )
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Local peft+transformers eval fallback.")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--eval-jsonl", type=Path, default=Path("data/mind2web/test_task.jsonl"))
    parser.add_argument("--sft-checkpoint", type=Path, default=Path("checkpoints/sft/final"))
    parser.add_argument("--grpo-checkpoint", type=Path, default=Path("checkpoints/grpo/final"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None, help="score only first N rows")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)

    trajectories = load_from_jsonl(args.eval_jsonl)
    if args.limit:
        trajectories = trajectories[: args.limit]
    print(f"[eval-local] scoring {len(trajectories)} rows against base/sft/grpo")

    print(f"[eval-local] loading base model: {args.base_model}")
    t0 = time.time()
    model, tokenizer = _load_base(args.base_model)
    print(f"[eval-local] base loaded in {time.time() - t0:.1f}s")

    from peft import PeftModel  # lazy import; keeps the module CI-safe

    # Attach SFT first; this wraps base into a PeftModel. Then load GRPO as
    # a second named adapter on the same PeftModel. Adapter swap is O(1).
    print(f"[eval-local] attaching SFT adapter: {args.sft_checkpoint}")
    peft_model = PeftModel.from_pretrained(
        model, str(args.sft_checkpoint), adapter_name="sft", is_trainable=False
    )
    print(f"[eval-local] attaching GRPO adapter: {args.grpo_checkpoint}")
    peft_model.load_adapter(str(args.grpo_checkpoint), adapter_name="grpo")
    peft_model.eval()

    # Adapter-diff sanity check: report whether SFT and GRPO adapter tensors
    # are literally identical. If they are, GRPO training produced zero
    # parameter change (sparse-reward collapse), which is a legitimate null
    # result and NOT a bug in the eval path. Caller can then trust that
    # equal sft/grpo scorecard numbers are the real training outcome.

    diffs: list[float] = []
    sft_params = {k: v for k, v in peft_model.named_parameters() if "lora_" in k and "sft" in k}
    grpo_params = {
        k.replace("grpo", "sft"): v
        for k, v in peft_model.named_parameters()
        if "lora_" in k and "grpo" in k
    }
    for key in sft_params:
        if key in grpo_params:
            diffs.append((sft_params[key].float() - grpo_params[key].float()).abs().max().item())
    if diffs:
        max_diff = max(diffs)
        mean_diff = sum(diffs) / len(diffs)
        print(
            f"[eval-local] adapter-diff: compared {len(diffs)} LoRA tensors; "
            f"max |sft-grpo|={max_diff:.6g}, mean |sft-grpo|={mean_diff:.6g}"
        )
        if max_diff < 1e-7:
            print(
                "[eval-local] WARNING: SFT and GRPO adapters are ESSENTIALLY IDENTICAL. "
                "GRPO training produced near-zero parameter movement. Expect "
                "equal sft/grpo scorecard numbers; this is a legitimate null "
                "result, not a bug."
            )
    else:
        print("[eval-local] adapter-diff: could not pair SFT and GRPO LoRA tensors by name")

    reports: list[ModelReport] = []

    # base: disable all adapters via peft context manager so the forward pass
    # routes through the raw base model.
    print("[eval-local] scoring base (adapters disabled)")
    t0 = time.time()
    with peft_model.disable_adapter():
        reports.append(_score(peft_model, tokenizer, trajectories, "base", args.max_new_tokens))
    print(f"[eval-local] base done in {time.time() - t0:.1f}s")
    write_per_model_json(reports[-1], args.results_dir)

    print("[eval-local] scoring sft")
    peft_model.set_adapter("sft")
    t0 = time.time()
    reports.append(_score(peft_model, tokenizer, trajectories, "sft", args.max_new_tokens))
    print(f"[eval-local] sft done in {time.time() - t0:.1f}s")
    write_per_model_json(reports[-1], args.results_dir)

    print("[eval-local] scoring grpo")
    peft_model.set_adapter("grpo")
    t0 = time.time()
    reports.append(_score(peft_model, tokenizer, trajectories, "grpo", args.max_new_tokens))
    print(f"[eval-local] grpo done in {time.time() - t0:.1f}s")
    write_per_model_json(reports[-1], args.results_dir)

    write_scorecard(reports, args.results_dir / "scorecard.md")
    print(f"[eval-local] wrote {args.results_dir / 'scorecard.md'}")
    for r in reports:
        print(
            f"[eval-local] {r.model_tag}: "
            f"exact={r.exact_match_rate() * 100:.2f}% "
            f"partial={r.partial_credit_rate() * 100:.2f}% "
            f"avg_reward={r.avg_reward():.3f}"
        )


if __name__ == "__main__":
    main()
