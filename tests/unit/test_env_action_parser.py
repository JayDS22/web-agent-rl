"""Parser tests for the four canonical action verbs."""

from __future__ import annotations

from src.env.action_parser import parse_action


def test_click_simple() -> None:
    a = parse_action("click(login_btn)")
    assert a is not None
    assert a.kind == "click"
    assert a.element_id == "login_btn"


def test_click_with_whitespace() -> None:
    a = parse_action("  click(  12  )  ")
    assert a is not None
    assert a.kind == "click"
    assert a.element_id == "12"


def test_type_simple() -> None:
    a = parse_action("type(username, 'tomsmith')")
    assert a is not None
    assert a.kind == "type"
    assert a.element_id == "username"
    assert a.value == "tomsmith"


def test_type_with_escaped_quote() -> None:
    a = parse_action("type(search, 'it\\'s complicated')")
    assert a is not None
    assert a.kind == "type"
    assert a.value == "it's complicated"


def test_scroll_down() -> None:
    a = parse_action("scroll(down)")
    assert a is not None
    assert a.kind == "scroll"
    assert a.value == "down"


def test_scroll_normalized_lower() -> None:
    a = parse_action("scroll(UP)")
    assert a is not None
    assert a.value == "up"


def test_submit() -> None:
    a = parse_action("submit()")
    assert a is not None
    assert a.kind == "submit"
    assert a.element_id == ""
    assert a.value == ""


def test_unknown_verb_returns_none() -> None:
    assert parse_action("hover(button)") is None


def test_malformed_returns_none() -> None:
    assert parse_action("click(") is None
    assert parse_action("") is None
    assert parse_action("click") is None
