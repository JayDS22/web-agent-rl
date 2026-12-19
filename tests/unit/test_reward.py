"""Reward-function unit tests. One test per tier plus edge cases."""

from __future__ import annotations

import pytest

from src.reward.task_reward import (
    REWARD_ACTION_TYPE_ONLY,
    REWARD_EXACT,
    REWARD_SYNTACTIC,
    REWARD_WRONG,
    parse_action,
    task_reward,
)


def test_exact_match_click() -> None:
    assert task_reward("click(submit_btn)", "click(submit_btn)") == REWARD_EXACT


def test_exact_match_type() -> None:
    assert (
        task_reward("type(email, 'jay@example.com')", "type(email, 'jay@example.com')")
        == REWARD_EXACT
    )


def test_action_type_only_credit_click_wrong_element() -> None:
    assert task_reward("click(cancel_btn)", "click(submit_btn)") == REWARD_ACTION_TYPE_ONLY


def test_syntactic_credit_wrong_action_type_but_valid() -> None:
    # prediction parses, action type differs from ground truth
    assert task_reward("type(submit_btn, 'x')", "click(submit_btn)") == REWARD_SYNTACTIC


def test_wrong_credit_unparseable() -> None:
    # free-form text not matching any of the four primitives
    assert task_reward("I would click the submit button", "click(submit_btn)") == REWARD_WRONG


def test_submit_exact() -> None:
    assert task_reward("submit()", "submit()") == REWARD_EXACT


def test_submit_wrong_type_syntactic() -> None:
    assert task_reward("click(form)", "submit()") == REWARD_SYNTACTIC


def test_scroll_exact() -> None:
    assert task_reward("scroll(down)", "scroll(down)") == REWARD_EXACT


def test_scroll_wrong_direction_action_type_credit() -> None:
    assert task_reward("scroll(up)", "scroll(down)") == REWARD_ACTION_TYPE_ONLY


def test_bounded_zero_one() -> None:
    cases = [
        ("click(a)", "click(a)"),
        ("click(a)", "click(b)"),
        ("click(a)", "type(a, 'x')"),
        ("garbage", "click(a)"),
        ("submit()", "submit()"),
        ("scroll(down)", "scroll(down)"),
    ]
    for pred, gt in cases:
        r = task_reward(pred, gt)
        assert 0.0 <= r <= 1.0


def test_rejects_malformed_ground_truth() -> None:
    with pytest.raises(ValueError):
        task_reward("click(a)", "not an action")


def test_parse_action_click() -> None:
    p = parse_action("click(submit_btn)")
    assert p is not None
    assert p.action_type == "click" and p.element_id == "submit_btn"


def test_parse_action_type_with_quote_escape() -> None:
    p = parse_action("type(input_1, 'it\\'s fine')")
    assert p is not None
    assert p.value == "it's fine"


def test_parse_action_invalid_returns_none() -> None:
    assert parse_action("click_submit") is None
    assert parse_action("click()") is None
