"""Playwright wrapper exposing a gym-style env for the trained agent.

Usage (requires `pip install -e .[demo]`):

    from src.env.browser import BrowserEnv
    from src.env.tasks import TASKS

    env = BrowserEnv(headless=True)
    try:
        obs = env.reset(TASKS["heroku-login"])
        while not obs.done:
            action_str = model.predict(obs.messages)
            obs = env.step(action_str)
    finally:
        env.close()

Design notes:
  - Playwright is lazy-imported so this module itself is CI-safe (CI
    does not install the `demo` extras).
  - Clickable/typeable elements get a stable `data-wa-id` attribute
    injected into the DOM on every observation; the model's
    `click(id)` / `type(id, 'val')` match against those IDs.
  - HTML returned to the model is cleaned and truncated via the same
    helpers as the training data (`src.data.mind2web`), so the live
    observation distribution matches the trained distribution.
  - Each step() appends to action_history; messages are rendered in
    the same chat format as `src.train.sft.format_example`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.data.mind2web import clean_html, truncate_to_token_budget
from src.env.action_parser import ParsedAction, parse_action
from src.env.tasks import Task

# Script executed inside the page to label clickable/typeable elements
# with data-wa-id="N". Deterministic, idempotent, cheap.
_INJECT_IDS_JS = """
() => {
  const sel = 'a, button, input, select, textarea, [role="button"], [role="link"]';
  const nodes = document.querySelectorAll(sel);
  let i = 0;
  nodes.forEach((n) => {
    n.setAttribute('data-wa-id', String(i));
    i += 1;
  });
  return i;
}
"""


@dataclass
class Observation:
    task: Task
    step_index: int
    html: str
    action_history: list[str] = field(default_factory=list)
    done: bool = False
    reward: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)


class BrowserEnv:
    """Playwright-backed single-browser-page environment."""

    def __init__(self, headless: bool = True, nav_timeout_ms: int = 15_000) -> None:
        self._headless = headless
        self._nav_timeout_ms = nav_timeout_ms
        self._pw: Any = None
        self._browser: Any = None
        self._page: Any = None
        self._task: Task | None = None
        self._history: list[str] = []
        self._step_index: int = 0

    # ---- lifecycle ------------------------------------------------------
    def _ensure_started(self) -> None:
        if self._pw is not None:
            return
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=self._headless)
        self._page = self._browser.new_context().new_page()
        self._page.set_default_navigation_timeout(self._nav_timeout_ms)

    def close(self) -> None:
        if self._browser is not None:
            self._browser.close()
            self._browser = None
        if self._pw is not None:
            self._pw.stop()
            self._pw = None
        self._page = None

    # ---- gym-ish interface ---------------------------------------------
    def reset(self, task: Task) -> Observation:
        self._ensure_started()
        assert self._page is not None
        self._task = task
        self._history = []
        self._step_index = 0
        self._page.goto(task.url, wait_until="domcontentloaded")
        return self._observe()

    def step(self, action_raw: str) -> Observation:
        if self._task is None:
            raise RuntimeError("reset() before step()")
        assert self._page is not None

        parsed = parse_action(action_raw)
        info: dict[str, Any] = {"raw_action": action_raw, "parsed": parsed}

        action_succeeded = False
        if parsed is not None:
            try:
                self._execute(parsed)
                action_succeeded = True
            except Exception as err:
                info["execution_error"] = repr(err)

        self._history.append(action_raw)
        self._step_index += 1

        obs = self._observe()
        obs.info.update(info)
        obs.info["action_succeeded"] = action_succeeded

        # Terminal conditions: success predicate fires, or we exhausted
        # the per-task step budget. Reward is binary at termination.
        reached_budget = self._step_index >= self._task.max_steps
        try:
            task_done = self._task.success_fn(obs.html, self._page.url)
        except Exception:
            task_done = False

        if task_done:
            obs.done = True
            obs.reward = 1.0
        elif reached_budget:
            obs.done = True
            obs.reward = 0.0

        return obs

    # ---- internals ------------------------------------------------------
    def _execute(self, action: ParsedAction) -> None:
        """Dispatch a ParsedAction onto the current page."""
        assert self._page is not None

        if action.kind == "click":
            selector = f"[data-wa-id='{action.element_id}']"
            self._page.locator(selector).first.click(timeout=5_000)
            self._page.wait_for_load_state("domcontentloaded", timeout=self._nav_timeout_ms)
        elif action.kind == "type":
            selector = f"[data-wa-id='{action.element_id}']"
            # fill() both focuses and sets value; works for input/textarea.
            self._page.locator(selector).first.fill(action.value, timeout=5_000)
        elif action.kind == "scroll":
            delta = 600 if action.value == "down" else -600
            self._page.mouse.wheel(0, delta)
        elif action.kind == "submit":
            # No single "submit" primitive; try pressing Enter on the focused
            # element, which fires the common form-submit path.
            self._page.keyboard.press("Enter")
            self._page.wait_for_load_state("domcontentloaded", timeout=self._nav_timeout_ms)

    def _observe(self) -> Observation:
        assert self._page is not None
        assert self._task is not None

        # Inject IDs, then grab the live HTML. Cheap enough to redo every step.
        self._page.evaluate(_INJECT_IDS_JS)
        raw_html = self._page.content()
        cleaned = clean_html(raw_html)
        truncated = truncate_to_token_budget(cleaned)

        return Observation(
            task=self._task,
            step_index=self._step_index,
            html=truncated,
            action_history=list(self._history),
        )
