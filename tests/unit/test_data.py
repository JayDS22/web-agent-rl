"""Tests for the Mind2Web data pipeline. GPU-free, fixture-driven."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.mind2web import (
    ACTION_TYPES,
    HTML_TOKEN_LIMIT,
    Trajectory,
    canonicalize_action,
    clean_html,
    load_from_jsonl,
    truncate_to_token_budget,
    write_jsonl,
)

FIXTURES = Path(__file__).parent.parent / "fixtures"


def test_fixture_loads_ten_trajectories() -> None:
    rows = load_from_jsonl(FIXTURES / "mind2web_sample.jsonl")
    assert len(rows) == 10
    assert all(isinstance(r, Trajectory) for r in rows)


def test_action_vocabulary_is_bounded() -> None:
    rows = load_from_jsonl(FIXTURES / "mind2web_sample.jsonl")
    for r in rows:
        head = r.ground_truth_action.split("(")[0]
        assert head in ACTION_TYPES, f"unknown action type {head!r} in {r.ground_truth_action}"


def test_clean_html_is_deterministic() -> None:
    raw = """
    <html>
      <head><style>body { color: red; }</style></head>
      <body>
        <!-- some comment -->
        <script>alert('x')</script>
        <button id="go">Go</button>
      </body>
    </html>
    """
    first = clean_html(raw)
    second = clean_html(raw)
    assert first == second
    assert "script" not in first.lower()
    assert "<style" not in first.lower()
    assert "some comment" not in first


def test_clean_html_preserves_interactive_elements() -> None:
    raw = '<button id="buy" data-sku="42">Buy</button>'
    out = clean_html(raw)
    assert 'id="buy"' in out
    assert 'data-sku="42"' in out


def test_truncate_to_token_budget_short_input_untouched() -> None:
    short = "<html><body>hi</body></html>"
    assert truncate_to_token_budget(short) == short


def test_truncate_to_token_budget_bounds_long_input() -> None:
    long = "<div>" + ("x" * 100_000) + "</div>"
    truncated = truncate_to_token_budget(long, max_tokens=HTML_TOKEN_LIMIT)
    # Fallback path: 8192 * 4 = 32768 chars. tiktoken path: ~8192 tokens worth.
    # Either way, the output is strictly shorter than the raw input.
    assert len(truncated) < len(long)


def test_canonicalize_click() -> None:
    assert canonicalize_action("click", "btn-42") == "click(btn-42)"


def test_canonicalize_type_escapes_quotes() -> None:
    out = canonicalize_action("type", "input-1", "it's working")
    assert out == "type(input-1, 'it\\'s working')"


def test_canonicalize_scroll_defaults_to_down() -> None:
    assert canonicalize_action("scroll", "_") == "scroll(down)"


def test_canonicalize_scroll_respects_value() -> None:
    assert canonicalize_action("scroll", "_", "UP") == "scroll(up)"


def test_canonicalize_submit_ignores_other_args() -> None:
    assert canonicalize_action("submit", "anything", "anything") == "submit()"


def test_canonicalize_rejects_unknown_action() -> None:
    with pytest.raises(ValueError):
        canonicalize_action("teleport", "x")


def test_write_then_read_roundtrip(tmp_path: Path) -> None:
    original = load_from_jsonl(FIXTURES / "mind2web_sample.jsonl")
    out = tmp_path / "roundtrip.jsonl"
    write_jsonl(original, out)
    rehydrated = load_from_jsonl(out)
    assert rehydrated == original
