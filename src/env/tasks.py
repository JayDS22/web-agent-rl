"""Task templates for Phase 2 live-browser demo.

Three free public demo sites, chosen for stability and no auth friction:
  1. the-internet.herokuapp.com/login
  2. the-internet.herokuapp.com/add_remove_elements/
  3. saucedemo.com

Each Task has a start URL, a natural-language description the model sees
as part of its prompt, and a success predicate that checks the page
state after the agent has run. Success predicates are pure functions
over cleaned HTML + current URL so they can be unit-tested without a
live browser.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    task_id: str
    url: str
    description: str
    max_steps: int
    success_fn: Callable[[str, str], bool]
    """success_fn(final_html: str, final_url: str) -> bool"""


def _success_login(final_html: str, final_url: str) -> bool:
    """Login success: redirected to /secure and the flash message is present."""
    return "/secure" in final_url and "You logged into a secure area" in final_html


def _success_add_three_elements(final_html: str, final_url: str) -> bool:
    """Add/remove success: 3 Delete buttons present on the page after Add x3."""
    return final_html.count('class="added-manually"') >= 3


def _success_add_to_cart(final_html: str, final_url: str) -> bool:
    """Sauce Demo add-to-cart: cart badge is rendered. The class attribute
    is written by the live page as class="shopping_cart_badge" or ' ' depending
    on rendering context, so match the class name token directly."""
    return "shopping_cart_badge" in final_html


TASKS: dict[str, Task] = {
    "heroku-login": Task(
        task_id="heroku-login",
        url="https://the-internet.herokuapp.com/login",
        description=(
            "Log in with username 'tomsmith' and password "
            "'SuperSecretPassword!'. Click the Login button to submit."
        ),
        max_steps=4,
        success_fn=_success_login,
    ),
    "heroku-add-remove": Task(
        task_id="heroku-add-remove",
        url="https://the-internet.herokuapp.com/add_remove_elements/",
        description="Click the 'Add Element' button exactly three times.",
        max_steps=5,
        success_fn=_success_add_three_elements,
    ),
    "saucedemo-cart": Task(
        task_id="saucedemo-cart",
        url="https://www.saucedemo.com/",
        description=(
            "Log in with username 'standard_user' and password 'secret_sauce'. "
            "Then add one item to the shopping cart."
        ),
        max_steps=8,
        success_fn=_success_add_to_cart,
    ),
}


def all_tasks() -> list[Task]:
    """Return tasks in a stable order for scorecard reproducibility."""
    return [TASKS[k] for k in sorted(TASKS.keys())]
