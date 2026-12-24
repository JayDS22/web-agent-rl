"""Success-predicate tests against recorded DOM snapshots.

Keeps CI off of a live browser. The strings below mirror the markers
the real pages return; verified by hand against the public URLs at
ingestion time.
"""

from __future__ import annotations

from src.env.tasks import TASKS, all_tasks


def test_task_registry_covers_three_sites() -> None:
    task_ids = {t.task_id for t in all_tasks()}
    assert task_ids == {"heroku-login", "heroku-add-remove", "saucedemo-cart"}


def test_login_success_predicate_true() -> None:
    html = "<div class='flash success'>You logged into a secure area!</div>"
    url = "https://the-internet.herokuapp.com/secure"
    assert TASKS["heroku-login"].success_fn(html, url) is True


def test_login_success_predicate_false_wrong_url() -> None:
    html = "You logged into a secure area!"
    url = "https://the-internet.herokuapp.com/login"
    assert TASKS["heroku-login"].success_fn(html, url) is False


def test_login_success_predicate_false_missing_marker() -> None:
    url = "https://the-internet.herokuapp.com/secure"
    assert TASKS["heroku-login"].success_fn("<html></html>", url) is False


def test_add_remove_success_predicate_three_elements() -> None:
    html = """
    <button class="added-manually">Delete</button>
    <button class="added-manually">Delete</button>
    <button class="added-manually">Delete</button>
    """
    assert TASKS["heroku-add-remove"].success_fn(html, "https://x") is True


def test_add_remove_success_predicate_two_elements_fails() -> None:
    html = """
    <button class="added-manually">Delete</button>
    <button class="added-manually">Delete</button>
    """
    assert TASKS["heroku-add-remove"].success_fn(html, "https://x") is False


def test_saucedemo_cart_success_predicate() -> None:
    html = "<span class='shopping_cart_badge'>1</span>"
    assert (
        TASKS["saucedemo-cart"].success_fn(html, "https://www.saucedemo.com/inventory.html") is True
    )


def test_saucedemo_cart_empty_fails() -> None:
    assert TASKS["saucedemo-cart"].success_fn("<html></html>", "https://x") is False


def test_task_descriptions_nonempty() -> None:
    for t in all_tasks():
        assert t.description.strip(), f"task {t.task_id} has empty description"
        assert t.url.startswith("https://"), f"task {t.task_id} url not https"
        assert t.max_steps > 0
