"""Integration smoke: spawn a vLLM server on a small model and send 5 trajectory prompts.

Gated behind the `gpu` pytest marker because:
  - vLLM startup needs CUDA (or an MPS fallback with a small test model).
  - CI does not install vllm (too heavy). CI skips this file entirely via
    `--ignore=tests/integration` in .github/workflows/ci.yml.

Run manually on a GPU box with:
  pip install vllm openai
  pytest tests/integration/test_vllm_end_to_end.py -m gpu
"""

from __future__ import annotations

import os
import socket
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from src.data.mind2web import load_from_jsonl

pytestmark = pytest.mark.gpu

FIXTURES = Path(__file__).parent.parent / "fixtures"
TEST_MODEL = os.environ.get("WEB_AGENT_TEST_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
SERVED_MODEL_NAME = "web-agent-rl/smoke"
PORT = 8765
STARTUP_TIMEOUT_S = 180


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0


@pytest.fixture(scope="module")
def vllm_server() -> Iterator[subprocess.Popen[bytes]]:
    cmd = [
        "vllm",
        "serve",
        TEST_MODEL,
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.5",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    deadline = time.time() + STARTUP_TIMEOUT_S
    try:
        while time.time() < deadline:
            if _port_open("127.0.0.1", PORT):
                break
            if proc.poll() is not None:
                raise RuntimeError("vllm exited before port opened")
            time.sleep(2.0)
        else:
            raise TimeoutError(f"vllm did not open port {PORT} within {STARTUP_TIMEOUT_S}s")
        yield proc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_five_trajectories_return_nonempty_actions(vllm_server: subprocess.Popen[bytes]) -> None:
    _ = vllm_server  # fixture does the work; parameter kept for dep injection
    from openai import OpenAI

    client = OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="dummy")

    rows = load_from_jsonl(FIXTURES / "mind2web_sample.jsonl")[:5]
    for row in rows:
        messages = [
            {"role": "system", "content": "Respond with one web action."},
            {
                "role": "user",
                "content": f"Task: {row.task_description}\nHTML: {row.html}",
            },
        ]
        resp = client.chat.completions.create(
            model=SERVED_MODEL_NAME,
            messages=messages,
            temperature=0.0,
            max_tokens=32,
        )
        content = (resp.choices[0].message.content or "").strip()
        assert content, f"empty response for task {row.task_id}"
