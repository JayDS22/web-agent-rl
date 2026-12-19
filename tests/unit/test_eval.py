"""Eval smoke test using fixtures. GPU-free; exercises the scorer path."""

from __future__ import annotations

from pathlib import Path

from src.data.mind2web import load_from_jsonl
from src.eval.completion_rate import (
    dry_run_pipeline,
    render_messages,
    write_scorecard,
)
from src.reward.task_reward import REWARD_EXACT

FIXTURES = Path(__file__).parent.parent / "fixtures"


def test_dry_run_scores_identity_at_max() -> None:
    rows = load_from_jsonl(FIXTURES / "mind2web_sample.jsonl")
    report = dry_run_pipeline(rows)
    assert len(report.rows) == len(rows)
    assert report.exact_match_rate() == 1.0
    assert all(r.reward == REWARD_EXACT for r in report.rows)
    assert report.avg_reward() == REWARD_EXACT


def test_render_messages_has_system_and_user() -> None:
    rows = load_from_jsonl(FIXTURES / "mind2web_sample.jsonl")
    messages = render_messages(rows[0])
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert rows[0].task_description in messages[1]["content"]


def test_scorecard_writes_markdown(tmp_path: Path) -> None:
    rows = load_from_jsonl(FIXTURES / "mind2web_sample.jsonl")
    report = dry_run_pipeline(rows)
    out = tmp_path / "scorecard.md"
    write_scorecard([report], out)
    text = out.read_text()
    assert "scorecard" in text.lower()
    assert "identity-smoke" in text
    assert "100.00%" in text  # exact-match-rate rendered
