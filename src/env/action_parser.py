"""Parse canonical actions emitted by the Phase 1 model.

The model outputs strings in the format defined in src/data/mind2web.py:
  click(ELEMENT_ID)
  type(ELEMENT_ID, 'VALUE')
  scroll(DIR)
  submit()

This module parses those strings into structured ParsedAction tuples
that the Playwright wrapper and success predicates consume. Pure
Python, no browser dependency, unit-testable in CI.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

ActionType = Literal["click", "type", "scroll", "submit"]

_CLICK_RE = re.compile(r"^\s*click\(\s*([^)]+?)\s*\)\s*$")
_TYPE_RE = re.compile(r"^\s*type\(\s*([^,]+?)\s*,\s*'((?:[^'\\]|\\.)*)'\s*\)\s*$")
_SCROLL_RE = re.compile(r"^\s*scroll\(\s*([^)]+?)\s*\)\s*$")
_SUBMIT_RE = re.compile(r"^\s*submit\(\s*\)\s*$")


@dataclass(frozen=True)
class ParsedAction:
    """Structured form of a canonical action string. Immutable."""

    kind: ActionType
    element_id: str = ""
    value: str = ""


def parse_action(raw: str) -> ParsedAction | None:
    """Parse a raw model output into ParsedAction or None if malformed.

    Returning None (not raising) matches how the reward function tolerates
    unparseable completions. Caller decides whether to treat as syntactic-
    fail reward or hard stop.
    """
    m = _CLICK_RE.match(raw)
    if m:
        return ParsedAction(kind="click", element_id=m.group(1).strip())

    m = _TYPE_RE.match(raw)
    if m:
        value = m.group(2).replace("\\'", "'")
        return ParsedAction(kind="type", element_id=m.group(1).strip(), value=value)

    m = _SCROLL_RE.match(raw)
    if m:
        return ParsedAction(kind="scroll", value=m.group(1).strip().lower())

    m = _SUBMIT_RE.match(raw)
    if m:
        return ParsedAction(kind="submit")

    return None
