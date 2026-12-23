"""Mind2Web data loader + preprocessor.

Takes the raw osunlp/Mind2Web dataset off HuggingFace and lowers it into the
flat per-step Trajectory tuples the SFT and GRPO trainers consume.

Design notes:
  - One row per (task, step), not per full trajectory, so Trainer can shuffle
    across steps without losing context (action_history rebuilds it per row).
  - HTML is cleaned (strip script/style/comments) and token-bounded to 8K
    via tiktoken cl100k_base as a cheap proxy for Qwen2.5's tokenizer. The
    trainer can retokenize with its own tokenizer; this keeps the JSONL
    portable across models.
  - Deterministic: fixed seed, stable sort order, tested on fixtures.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

HTML_TOKEN_LIMIT = 8192
CL100K_APPROX_CHARS_PER_TOKEN = 4  # fallback when tiktoken is unavailable

# Four action primitives the reward function recognizes. Extending here
# requires matching changes in src/reward/task_reward.py.
ACTION_TYPES = ("click", "type", "scroll", "submit")


class Trajectory(BaseModel):
    """One flattened (task, step) row. Trainer input unit."""

    task_id: str
    task_description: str
    step_index: int
    html: str = Field(..., description="cleaned HTML, truncated to HTML_TOKEN_LIMIT tokens")
    action_history: list[str] = Field(
        default_factory=list,
        description="serialized prior actions in chronological order",
    )
    ground_truth_action: str = Field(
        ...,
        description="canonicalized action string, e.g. click(button_submit) or type(input_q, 'hello')",
    )


# -- HTML cleaning -----------------------------------------------------------

_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_WHITESPACE_RE = re.compile(r"[\t\r\n]+|  +")


def clean_html(raw: str) -> str:
    """Strip script/style/comments and collapse whitespace. Deterministic."""
    without_scripts = _SCRIPT_STYLE_RE.sub("", raw)
    without_comments = _COMMENT_RE.sub("", without_scripts)
    collapsed = _WHITESPACE_RE.sub(" ", without_comments)
    return collapsed.strip()


def truncate_to_token_budget(text: str, max_tokens: int = HTML_TOKEN_LIMIT) -> str:
    """Token-bounded truncation.

    Tries tiktoken cl100k_base for accuracy; falls back to a char-count
    estimate so CI (which does not install tiktoken) still works.
    """
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        tokens = enc.encode(text, disallowed_special=())
        if len(tokens) <= max_tokens:
            return text
        decoded: str = enc.decode(tokens[:max_tokens])
        return decoded
    except ImportError:
        max_chars = max_tokens * CL100K_APPROX_CHARS_PER_TOKEN
        if len(text) <= max_chars:
            return text
        return text[:max_chars]


# -- Action canonicalization -------------------------------------------------


def canonicalize_action(action_type: str, element_id: str, value: str | None = None) -> str:
    """Convert a raw Mind2Web action into the canonical syntax the reward checks.

    Grammar:
      click(ELEMENT_ID)
      type(ELEMENT_ID, 'VALUE')
      scroll(DIR)
      submit()
    """
    action_type = action_type.strip().lower()
    if action_type not in ACTION_TYPES:
        raise ValueError(f"unknown action_type: {action_type!r}")
    if action_type == "click":
        return f"click({element_id})"
    if action_type == "type":
        safe = (value or "").replace("'", "\\'")
        return f"type({element_id}, '{safe}')"
    if action_type == "scroll":
        direction = (value or "down").lower()
        return f"scroll({direction})"
    return "submit()"


# -- Dataset loading ---------------------------------------------------------


def _iter_raw_mind2web(split: str) -> Iterator[dict[str, Any]]:
    """Stream the raw HF dataset. Imported lazily so CI without `datasets` still works."""
    from datasets import load_dataset

    ds = load_dataset("osunlp/Mind2Web", split=split)
    yield from ds


def _flatten_record(record: dict[str, Any]) -> Iterator[Trajectory]:
    """Expand one Mind2Web task record into per-step Trajectory rows.

    The Mind2Web schema has an `actions` list per task. Each action ships
    with its own HTML snapshot (`cleaned_html`) and a `pos_candidates` list;
    the first pos candidate is the ground-truth element.
    """
    task_id = str(record.get("annotation_id") or record.get("task_id") or "unknown")
    task_description = str(record.get("confirmed_task") or record.get("task") or "")
    history: list[str] = []
    actions = record.get("actions") or []
    for i, action in enumerate(actions):
        raw_html = action.get("cleaned_html") or action.get("raw_html") or ""
        cleaned = clean_html(raw_html)
        truncated = truncate_to_token_budget(cleaned)

        pos_candidates = action.get("pos_candidates") or []
        if not pos_candidates:
            # No positive candidate means no learnable ground truth; skip.
            continue
        gt = pos_candidates[0]
        element_id = str(gt.get("backend_node_id") or gt.get("id") or "?")
        operation = action.get("operation") or {}
        op_type = str(operation.get("op") or "click").lower()
        value = operation.get("value")

        try:
            canonical = canonicalize_action(op_type, element_id, value)
        except ValueError:
            continue

        yield Trajectory(
            task_id=task_id,
            task_description=task_description,
            step_index=i,
            html=truncated,
            action_history=list(history),
            ground_truth_action=canonical,
        )
        history.append(canonical)


def load_split(split: str) -> list[Trajectory]:
    """Materialize a full split as a list of Trajectory rows."""
    out: list[Trajectory] = []
    for record in _iter_raw_mind2web(split):
        out.extend(_flatten_record(record))
    return out


def load_from_jsonl(path: Path) -> list[Trajectory]:
    """Re-hydrate Trajectories from a previously-serialized JSONL."""
    with path.open("r", encoding="utf-8") as fh:
        return [Trajectory.model_validate_json(line) for line in fh if line.strip()]


def write_jsonl(trajectories: list[Trajectory], path: Path) -> None:
    """Serialize trajectories to one JSON object per line. Deterministic order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for t in trajectories:
            fh.write(t.model_dump_json() + "\n")


# -- CLI ---------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and preprocess Mind2Web.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/mind2web"),
        help="output directory for JSONL files",
    )
    parser.add_argument(
        "--eval-size",
        type=int,
        default=500,
        help="rows to carve from the tail of train into test_task.jsonl (paper's "
        "test_task/_website/_domain splits are not on the HF Hub, so we hold out "
        "a deterministic tail slice from the single available split)",
    )
    args = parser.parse_args()

    train_path = args.out_dir / "train.jsonl"
    test_path = args.out_dir / "test_task.jsonl"

    # Reuse the existing materialized JSONL if present. First-run downloads
    # from HF Hub; reruns (including resumes after a failed stage) reload
    # cheap from disk.
    if train_path.exists():
        print(f"[mind2web] reusing existing {train_path}")
        all_trajectories = load_from_jsonl(train_path)
    else:
        print("[mind2web] loading split: train from HF Hub")
        all_trajectories = load_split("train")

    if len(all_trajectories) <= args.eval_size:
        raise ValueError(
            f"train has only {len(all_trajectories)} rows; need > {args.eval_size} "
            f"to carve an eval set. Lower --eval-size."
        )

    # Deterministic tail slice. HF load_dataset returns stable order given
    # the same dataset revision, so train[:-N] / train[-N:] is reproducible.
    eval_rows = all_trajectories[-args.eval_size :]
    train_rows = all_trajectories[: -args.eval_size]

    write_jsonl(train_rows, train_path)
    print(f"[mind2web] wrote {len(train_rows)} rows -> {train_path}")
    write_jsonl(eval_rows, test_path)
    print(f"[mind2web] wrote {len(eval_rows)} rows -> {test_path}")


if __name__ == "__main__":
    main()
