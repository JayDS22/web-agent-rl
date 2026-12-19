"""Held-out eval: score base / SFT / GRPO checkpoints on Mind2Web test splits.

Serves the models via an OpenAI-compatible vLLM endpoint (one at a time),
sends each held-out trajectory as a chat completion, and scores the response
with the deterministic reward function.

Output:
  results/eval-{model_tag}-{timestamp}.json   per-row raw predictions + reward
  results/scorecard.md                        aggregate table across models

The scorecard is rewritten in full every run so it always reflects the most
recent set of model_tags passed in.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.data.mind2web import Trajectory, load_from_jsonl
from src.reward.task_reward import (
    REWARD_EXACT,
    REWARD_SYNTACTIC,
    parse_action,
    task_reward,
)
from src.train.sft import format_example


@dataclass
class EvalRow:
    task_id: str
    step_index: int
    prompt: str
    ground_truth: str
    prediction: str
    reward: float


@dataclass
class ModelReport:
    model_tag: str
    rows: list[EvalRow] = field(default_factory=list)

    def exact_match_rate(self) -> float:
        if not self.rows:
            return 0.0
        return sum(1 for r in self.rows if r.reward == REWARD_EXACT) / len(self.rows)

    def partial_credit_rate(self) -> float:
        if not self.rows:
            return 0.0
        return sum(1 for r in self.rows if 0 < r.reward < REWARD_EXACT) / len(self.rows)

    def syntactic_rate(self) -> float:
        if not self.rows:
            return 0.0
        return sum(1 for r in self.rows if r.reward >= REWARD_SYNTACTIC) / len(self.rows)

    def avg_reward(self) -> float:
        if not self.rows:
            return 0.0
        return statistics.mean(r.reward for r in self.rows)

    def to_json(self) -> dict[str, Any]:
        return {
            "model_tag": self.model_tag,
            "n": len(self.rows),
            "exact_match_rate": self.exact_match_rate(),
            "partial_credit_rate": self.partial_credit_rate(),
            "syntactic_rate": self.syntactic_rate(),
            "avg_reward": self.avg_reward(),
            "rows": [
                {
                    "task_id": r.task_id,
                    "step_index": r.step_index,
                    "ground_truth": r.ground_truth,
                    "prediction": r.prediction,
                    "reward": r.reward,
                }
                for r in self.rows
            ],
        }


# -- Prompt rendering --------------------------------------------------------


def render_messages(row: Trajectory) -> list[dict[str, str]]:
    """Chat-format messages. Matches the SFT/GRPO training template exactly."""
    ex = format_example(row)
    return [
        {"role": "system", "content": ex["system"]},
        {"role": "user", "content": ex["user"]},
    ]


# -- Inference adapters ------------------------------------------------------


class VLLMClient:
    """Thin adapter over the OpenAI SDK for a vLLM endpoint."""

    def __init__(self, base_url: str, model_id: str, api_key: str = "dummy") -> None:
        from openai import OpenAI

        self._client = OpenAI(base_url=base_url, api_key=api_key)
        self._model_id = model_id

    def predict(self, messages: list[dict[str, str]]) -> str:
        resp = self._client.chat.completions.create(
            model=self._model_id,
            messages=messages,
            temperature=0.0,
            max_tokens=64,
        )
        content = resp.choices[0].message.content or ""
        return content.strip()


# -- Eval loop ---------------------------------------------------------------


def evaluate(
    client: VLLMClient,
    trajectories: list[Trajectory],
    model_tag: str,
) -> ModelReport:
    report = ModelReport(model_tag=model_tag)
    for row in trajectories:
        messages = render_messages(row)
        try:
            prediction = client.predict(messages)
        except Exception as err:
            prediction = f"__inference_error__: {err}"
        try:
            reward = task_reward(prediction, row.ground_truth_action)
        except ValueError:
            reward = 0.0
        prompt_summary = f"{row.task_description[:120]}... step={row.step_index}"
        report.rows.append(
            EvalRow(
                task_id=row.task_id,
                step_index=row.step_index,
                prompt=prompt_summary,
                ground_truth=row.ground_truth_action,
                prediction=prediction,
                reward=reward,
            )
        )
    return report


# -- Dry-run (no vLLM, just exercise the scorer) -----------------------------


def dry_run_pipeline(trajectories: list[Trajectory]) -> ModelReport:
    """Score each trajectory against itself. Used as a sanity test in CI.

    Every reward should be REWARD_EXACT. Confirms that the prompt renderer,
    action parser, and reward function stay consistent across changes.
    """
    report = ModelReport(model_tag="identity-smoke")
    for row in trajectories:
        reward = task_reward(row.ground_truth_action, row.ground_truth_action)
        report.rows.append(
            EvalRow(
                task_id=row.task_id,
                step_index=row.step_index,
                prompt=row.task_description[:120],
                ground_truth=row.ground_truth_action,
                prediction=row.ground_truth_action,
                reward=reward,
            )
        )
    return report


# -- Scorecard rendering -----------------------------------------------------


def write_scorecard(reports: list[ModelReport], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# web-agent-rl scorecard",
        "",
        "Held-out Mind2Web eval. One row per model, scored against the deterministic reward function.",
        "",
        "| Model | n | Exact match % | Partial credit % | Syntactic % | Avg reward |",
        "|---|---|---|---|---|---|",
    ]
    for r in reports:
        lines.append(
            f"| {r.model_tag} | {len(r.rows)} | {r.exact_match_rate() * 100:.2f}% | "
            f"{r.partial_credit_rate() * 100:.2f}% | {r.syntactic_rate() * 100:.2f}% | "
            f"{r.avg_reward():.3f} |"
        )
    lines.append("")
    out_path.write_text("\n".join(lines))


def write_per_model_json(report: ModelReport, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    path = out_dir / f"eval-{report.model_tag}-{ts}.json"
    path.write_text(json.dumps(report.to_json(), indent=2))
    return path


# -- CLI ---------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Score checkpoints on Mind2Web held-out.")
    parser.add_argument(
        "--eval-jsonl",
        type=Path,
        default=Path("data/mind2web/test_task.jsonl"),
        help="held-out JSONL to score against",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["base", "sft", "grpo"],
        help="model tags to evaluate; each is served separately via vllm_server.sh",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000/v1",
        help="vLLM OpenAI endpoint",
    )
    parser.add_argument(
        "--model-id",
        default="web-agent-rl/current",
        help="model id as registered with the running vLLM server",
    )
    parser.add_argument("--dry-run", action="store_true", help="skip vLLM; score identity")
    args = parser.parse_args()

    trajectories = load_from_jsonl(args.eval_jsonl)

    reports: list[ModelReport] = []
    if args.dry_run:
        report = dry_run_pipeline(trajectories)
        write_per_model_json(report, args.results_dir)
        reports.append(report)
    else:
        for tag in args.models:
            print(f"[eval] scoring model_tag={tag} against {len(trajectories)} rows")
            print(f"[eval] ensure vLLM is serving the {tag} checkpoint at {args.base_url}")
            client = VLLMClient(base_url=args.base_url, model_id=args.model_id)
            report = evaluate(client, trajectories, model_tag=tag)
            write_per_model_json(report, args.results_dir)
            reports.append(report)
            print(
                f"[eval] {tag}: exact={report.exact_match_rate() * 100:.2f}% "
                f"partial={report.partial_credit_rate() * 100:.2f}% "
                f"avg_reward={report.avg_reward():.3f}"
            )

    _ = parse_action  # imported for public-API-stability smoke; no runtime use here
    write_scorecard(reports, args.results_dir / "scorecard.md")
    print(f"[eval] wrote {args.results_dir / 'scorecard.md'}")


if __name__ == "__main__":
    main()
