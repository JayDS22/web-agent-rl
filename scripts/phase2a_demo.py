"""Phase 2a demo: run the Phase 1 trained model against a live browser.

Loads JayDS22/qwen2.5-1.5b-mind2web-grpo (or a local checkpoint) via
HuggingFace Inference OR a local vLLM-served endpoint, iterates each
task in src/env/tasks.py, records per-task reward and step history.
Writes results/phase2a_scorecard.md.

Prerequisites (one-time, local):
    pip install -e ".[demo]"
    playwright install chromium

Usage:
    python scripts/phase2a_demo.py \
        --model-endpoint http://localhost:8000/v1 \
        --model-id web-agent-rl/grpo

For headed-browser screencap mode (slower, visible):
    python scripts/phase2a_demo.py --headed ...
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from typing import Any

from src.env.browser import BrowserEnv
from src.env.tasks import Task, all_tasks
from src.eval.completion_rate import VLLMClient
from src.train.sft import SYSTEM_PROMPT


def _render_messages(task_desc: str, html: str, history: list[str]) -> list[dict[str, str]]:
    """Match the SFT/GRPO prompt rendering so the live distribution matches."""
    if history:
        history_str = "Prior actions:\n" + "\n".join(
            f"  {i + 1}. {a}" for i, a in enumerate(history)
        )
    else:
        history_str = "Prior actions: (none)"
    user = f"Task: {task_desc}\n\n{history_str}\n\nHTML:\n{html}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def run_episode(env: BrowserEnv, client: VLLMClient, task: Task) -> dict[str, Any]:
    t0 = time.time()
    obs = env.reset(task)
    log: dict[str, Any] = {
        "task_id": task.task_id,
        "steps": [],
        "success": False,
        "reward": 0.0,
    }
    while not obs.done:
        messages = _render_messages(task.description, obs.html, obs.action_history)
        try:
            action_raw = client.predict(messages)
        except Exception as err:
            log["steps"].append({"error": f"inference_error: {err}"})
            break
        obs = env.step(action_raw)
        log["steps"].append(
            {
                "step": obs.step_index,
                "action": action_raw,
                "parsed": asdict(obs.info["parsed"]) if obs.info.get("parsed") else None,
                "action_succeeded": obs.info.get("action_succeeded"),
                "reward": obs.reward,
                "done": obs.done,
            }
        )
    log["success"] = obs.reward == 1.0
    log["reward"] = obs.reward
    log["wall_clock_s"] = round(time.time() - t0, 2)
    return log


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2a live-browser demo runner.")
    parser.add_argument("--model-endpoint", default="http://localhost:8000/v1")
    parser.add_argument("--model-id", default="web-agent-rl/grpo")
    parser.add_argument("--headed", action="store_true", help="show browser window")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="subset of task ids to run (default: all)",
    )
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    client = VLLMClient(base_url=args.model_endpoint, model_id=args.model_id)
    env = BrowserEnv(headless=not args.headed)

    tasks = all_tasks()
    if args.tasks:
        tasks = [t for t in tasks if t.task_id in set(args.tasks)]

    reports: list[dict[str, Any]] = []
    try:
        for t in tasks:
            print(f"[phase2a] running task={t.task_id}")
            report = run_episode(env, client, t)
            reports.append(report)
            print(
                f"[phase2a]   success={report['success']} "
                f"steps={len(report['steps'])} "
                f"wall_clock={report['wall_clock_s']}s"
            )
    finally:
        env.close()

    _write_scorecard(reports, args.results_dir / "phase2a_scorecard.md")
    (args.results_dir / f"phase2a_episodes-{int(time.time())}.json").write_text(
        json.dumps(reports, indent=2)
    )


def _write_scorecard(reports: list[dict[str, Any]], out_path: Path) -> None:
    n = len(reports)
    n_success = sum(1 for r in reports if r["success"])
    lines = [
        "# Phase 2a scorecard: Phase 1 model vs live demo sites",
        "",
        f"**Tasks:** {n}  |  **Success rate:** {n_success}/{n} ({100 * n_success / max(n, 1):.1f}%)",
        "",
        "| Task | Success | Steps | Wall-clock (s) |",
        "|---|---|---|---|",
    ]
    for r in reports:
        lines.append(
            f"| {r['task_id']} | {'OK' if r['success'] else 'FAIL'} | "
            f"{len(r['steps'])} | {r['wall_clock_s']} |"
        )
    out_path.write_text("\n".join(lines) + "\n")
    print(f"[phase2a] wrote {out_path}")


if __name__ == "__main__":
    main()
