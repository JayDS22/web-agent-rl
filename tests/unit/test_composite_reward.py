"""Unit tests for the Phase 3 composite reward.

Pure functions, so tests run in CI without any browser / GPU / model.
"""

from __future__ import annotations

from src.reward.composite_reward import (
    REWARD_ELEMENT_EXISTS,
    REWARD_EXECUTED,
    REWARD_INVALID,
    REWARD_PARSEABLE,
    StepOutcome,
    composite_episode_reward,
    dense_shaping,
    detect_repeat_loop,
    step_shaping_reward,
)

# ---- step_shaping_reward ---------------------------------------------------


def test_step_reward_executed_click() -> None:
    o = StepOutcome(action_raw="click(5)", action_succeeded=True, element_exists_in_dom=True)
    assert step_shaping_reward(o) == REWARD_EXECUTED


def test_step_reward_element_exists_but_execution_failed() -> None:
    o = StepOutcome(action_raw="click(5)", action_succeeded=False, element_exists_in_dom=True)
    assert step_shaping_reward(o) == REWARD_ELEMENT_EXISTS


def test_step_reward_parseable_but_no_element() -> None:
    o = StepOutcome(action_raw="click(9999)", action_succeeded=False, element_exists_in_dom=False)
    assert step_shaping_reward(o) == REWARD_PARSEABLE


def test_step_reward_invalid_parse() -> None:
    o = StepOutcome(action_raw="hover(5)", action_succeeded=False, element_exists_in_dom=False)
    assert step_shaping_reward(o) == REWARD_INVALID


def test_step_reward_scroll_executed() -> None:
    o = StepOutcome(action_raw="scroll(down)", action_succeeded=True, element_exists_in_dom=False)
    assert step_shaping_reward(o) == REWARD_EXECUTED


def test_step_reward_scroll_failed_falls_back_to_parseable() -> None:
    # scroll has no element target so element_exists_in_dom is irrelevant.
    o = StepOutcome(action_raw="scroll(up)", action_succeeded=False, element_exists_in_dom=False)
    assert step_shaping_reward(o) == REWARD_PARSEABLE


def test_step_reward_submit_executed() -> None:
    o = StepOutcome(action_raw="submit()", action_succeeded=True, element_exists_in_dom=False)
    assert step_shaping_reward(o) == REWARD_EXECUTED


# ---- dense_shaping ---------------------------------------------------------


def test_dense_shaping_empty_is_zero() -> None:
    assert dense_shaping([]) == 0.0


def test_dense_shaping_mean() -> None:
    outcomes = [
        StepOutcome(action_raw="click(1)", action_succeeded=True, element_exists_in_dom=True),
        StepOutcome(action_raw="click(2)", action_succeeded=True, element_exists_in_dom=True),
        StepOutcome(action_raw="garbage", action_succeeded=False, element_exists_in_dom=False),
    ]
    # (0.6 + 0.6 + 0.0) / 3 == 0.4
    assert abs(dense_shaping(outcomes) - 0.4) < 1e-9


# ---- detect_repeat_loop ----------------------------------------------------


def test_repeat_loop_three_identical_actions() -> None:
    assert detect_repeat_loop(["click(1)", "click(1)", "click(1)"]) is True


def test_repeat_loop_not_identical() -> None:
    assert detect_repeat_loop(["click(1)", "click(2)", "click(1)"]) is False


def test_repeat_loop_short_history() -> None:
    assert detect_repeat_loop(["click(1)", "click(1)"]) is False


def test_repeat_loop_uses_tail_only() -> None:
    # Earlier action differs, but the last 3 are identical => loop fired.
    assert detect_repeat_loop(["submit()", "click(1)", "click(1)", "click(1)"]) is True


def test_repeat_loop_custom_threshold() -> None:
    assert detect_repeat_loop(["click(1)", "click(1)"], threshold=2) is True
    assert detect_repeat_loop(["click(1)"], threshold=2) is False


def test_repeat_loop_threshold_one_is_disabled() -> None:
    # Guard against pathological threshold=1 (every single action would trip)
    assert detect_repeat_loop(["click(1)"], threshold=1) is False


# ---- composite_episode_reward ----------------------------------------------


def test_composite_success_plus_shaping() -> None:
    outcomes = [
        StepOutcome(action_raw="click(1)", action_succeeded=True, element_exists_in_dom=True),
        StepOutcome(action_raw="submit()", action_succeeded=True, element_exists_in_dom=False),
    ]
    # success 1.0 + shaping 0.3 * (0.6+0.6)/2 = 1.18
    assert abs(composite_episode_reward(task_success=True, outcomes=outcomes) - 1.18) < 1e-9


def test_composite_no_success_only_shaping() -> None:
    outcomes = [
        StepOutcome(action_raw="click(1)", action_succeeded=True, element_exists_in_dom=True),
    ]
    # success 0.0 + shaping 0.3 * 0.6 = 0.18
    assert abs(composite_episode_reward(task_success=False, outcomes=outcomes) - 0.18) < 1e-9


def test_composite_repeat_loop_zero() -> None:
    outcomes = [
        StepOutcome(action_raw="click(1)", action_succeeded=True, element_exists_in_dom=True),
        StepOutcome(action_raw="click(1)", action_succeeded=True, element_exists_in_dom=True),
        StepOutcome(action_raw="click(1)", action_succeeded=True, element_exists_in_dom=True),
    ]
    assert (
        composite_episode_reward(task_success=False, outcomes=outcomes, hit_repeat_loop=True) == 0.0
    )


def test_composite_empty_episode() -> None:
    assert composite_episode_reward(task_success=False, outcomes=[]) == 0.0
    assert composite_episode_reward(task_success=True, outcomes=[]) == 1.0
