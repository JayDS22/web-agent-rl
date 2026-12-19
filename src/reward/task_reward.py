"""Task reward for web-agent-rl.

Pure function, bounded [0, 1], no I/O. Called by:
  - GRPOTrainer (training loop, per rollout sample)
  - src/eval/completion_rate.py (held-out scoring)

Tiers (highest-wins, applied in order):
  0.6  exact element-id AND action-type match
  0.3  action-type correct, element-id wrong (partial credit for "clicked
       something but the wrong thing")
  0.1  action is syntactically valid (parses as one of the four primitives)
  0.0  otherwise

The reward is intentionally NOT a continuous function of string similarity.
Element ids are opaque; string distance between them is noise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Permissive regex: action_type(optional single arg, optional 'value')
# Examples that parse:
#   click(button_submit)
#   type(input_q, 'hello world')
#   scroll(down)
#   submit()
_ACTION_RE = re.compile(
    r"""^\s*
        (?P<action>click|type|scroll|submit)
        \s*\(
          \s*(?P<arg>[^,'")]*)?\s*
          (?:,\s*'(?P<val>(?:\\'|[^'])*)'\s*)?
        \)\s*$
    """,
    re.VERBOSE,
)

REWARD_EXACT = 0.6
REWARD_ACTION_TYPE_ONLY = 0.3
REWARD_SYNTACTIC = 0.1
REWARD_WRONG = 0.0


@dataclass(frozen=True)
class ParsedAction:
    """Parsed form of an action string. All four primitives flatten to this shape."""

    action_type: str  # one of click, type, scroll, submit
    element_id: str  # empty string for scroll/submit
    value: str | None  # Some for type(id, 'val') and scroll(dir); None otherwise


def parse_action(action: str) -> ParsedAction | None:
    """Parse a canonical action string. Returns None if the string is malformed."""
    m = _ACTION_RE.match(action)
    if not m:
        return None
    a = m.group("action")
    arg = (m.group("arg") or "").strip()
    val = m.group("val")
    # Unescape single quotes
    if val is not None:
        val = val.replace("\\'", "'")

    if a == "click":
        if not arg:
            return None
        return ParsedAction(action_type="click", element_id=arg, value=None)
    if a == "type":
        if not arg:
            return None
        return ParsedAction(action_type="type", element_id=arg, value=val or "")
    if a == "scroll":
        return ParsedAction(action_type="scroll", element_id="", value=arg or val or "down")
    # submit
    return ParsedAction(action_type="submit", element_id="", value=None)


def task_reward(predicted: str, ground_truth: str) -> float:
    """Score a predicted action against the ground truth.

    Pure, deterministic, bounded [0, 1]. Never raises; malformed predictions
    score 0.0.
    """
    pred = parse_action(predicted)
    gt = parse_action(ground_truth)

    if gt is None:
        # No valid ground truth is a dataset bug; refuse to score.
        raise ValueError(f"ground truth did not parse: {ground_truth!r}")

    if pred is None:
        return REWARD_WRONG

    exact_type = pred.action_type == gt.action_type
    # submit() and scroll(dir) have no element_id, so compare on action_type only.
    if gt.action_type in ("submit", "scroll"):
        if exact_type and pred.value == gt.value:
            return REWARD_EXACT
        if exact_type:
            return REWARD_ACTION_TYPE_ONLY
        return REWARD_SYNTACTIC

    # click or type: both element_id AND action_type must match for exact
    exact_elem = pred.element_id == gt.element_id
    if exact_type and exact_elem:
        return REWARD_EXACT
    if exact_type:
        return REWARD_ACTION_TYPE_ONLY
    return REWARD_SYNTACTIC
