"""Phase 3 composite reward: episode success + dense per-step shaping.

Implements the reward composition pre-registered in the Phase 3 roadmap:

  composite = SUCCESS_WEIGHT * task_success        (1.0 * bool)
            + SHAPING_WEIGHT * dense_shaping       (0.3 * mean step-reward)

Also implements the 3-step repeat-loop guard. When the agent emits the
same action three times in a row the episode terminates with reward 0.
Catches the common reward-hacking failure mode where the policy finds
a locally-high-shaping loop and stops making task progress.

In live online-RL settings there is no human-labeled ground-truth
action per step, so the "element-match" component of the Phase 1
reward adapts to:
  - 0.6  action parses AND executes successfully in the browser
         (clicked element exists, type field accepts input, etc.)
  - 0.3  action parses AND targets an element that exists in the DOM
         (but execution failed for some other reason, e.g. hidden)
  - 0.1  action parses syntactically but target element does not exist
  - 0.0  action does not parse

Pure Python, zero deps. Unit-testable in CI; used by the Phase 3
online RL loop at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from src.env.action_parser import parse_action

SUCCESS_WEIGHT: Final[float] = 1.0
SHAPING_WEIGHT: Final[float] = 0.3
REPEAT_TERMINATION_THRESHOLD: Final[int] = 3

REWARD_EXECUTED: Final[float] = 0.6
REWARD_ELEMENT_EXISTS: Final[float] = 0.3
REWARD_PARSEABLE: Final[float] = 0.1
REWARD_INVALID: Final[float] = 0.0


@dataclass(frozen=True)
class StepOutcome:
    """Per-step inputs the shaping reward consumes.

    All three flags are reported by the browser env at step() time:
      action_raw           : the raw model output
      action_succeeded     : True if browser.step() ran without exception
      element_exists_in_dom: True if the targeted data-wa-id exists before execution
    """

    action_raw: str
    action_succeeded: bool
    element_exists_in_dom: bool


def step_shaping_reward(outcome: StepOutcome) -> float:
    """Tiered per-step reward in [0, 0.6]. Mirrors Phase 1 reward tiers
    with the ground-truth-dependent `exact-match` tier replaced by
    execution success (which is observable in a live browser without
    a human label)."""
    parsed = parse_action(outcome.action_raw)
    if parsed is None:
        return REWARD_INVALID

    # Scroll/submit do not have a specific element target, so execution
    # success alone determines the tier for them.
    if parsed.kind in ("scroll", "submit"):
        return REWARD_EXECUTED if outcome.action_succeeded else REWARD_PARSEABLE

    if outcome.action_succeeded:
        return REWARD_EXECUTED
    if outcome.element_exists_in_dom:
        return REWARD_ELEMENT_EXISTS
    return REWARD_PARSEABLE


def dense_shaping(outcomes: list[StepOutcome]) -> float:
    """Mean of step shaping rewards across the episode. Returns 0.0 for
    empty episodes so the composite reward has a well-defined value."""
    if not outcomes:
        return 0.0
    return sum(step_shaping_reward(o) for o in outcomes) / len(outcomes)


def detect_repeat_loop(
    action_history: list[str],
    threshold: int = REPEAT_TERMINATION_THRESHOLD,
) -> bool:
    """True if the last `threshold` actions are byte-identical. Guards
    against the reward-hacking failure where the policy stalls in a
    locally-high-shaping action loop (e.g. click the same button over
    and over because it parses cleanly)."""
    if threshold < 2 or len(action_history) < threshold:
        return False
    tail = action_history[-threshold:]
    return len(set(tail)) == 1


def composite_episode_reward(
    task_success: bool,
    outcomes: list[StepOutcome],
    hit_repeat_loop: bool = False,
) -> float:
    """Compose the full episode reward per the pre-registered weights.

    hit_repeat_loop short-circuits to 0.0; callers should pass
    detect_repeat_loop(action_history) explicitly so the shaping term
    cannot reward the loop that caused termination.
    """
    if hit_repeat_loop:
        return 0.0
    success_component = SUCCESS_WEIGHT if task_success else 0.0
    shaping_component = SHAPING_WEIGHT * dense_shaping(outcomes)
    return success_component + shaping_component
