"""API checks. The /ask tests call Claude (about 2 cents per run) and need ANTHROPIC_API_KEY.

Run from the repo root: pytest tests/test_api.py
"""
import os

import pytest
from fastapi.testclient import TestClient

from api.main import app

needs_key = pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"), reason="needs ANTHROPIC_API_KEY")


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:  # "with" runs the start-up warm-up
        yield c


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_rejects_empty_question(client: TestClient) -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422


@needs_key
def test_answer_cites_gold_section(client: TestClient) -> None:
    body = client.post("/ask", json={"question": "Who is allowed to open the HP-40 hydraulic circuit?"}).json()
    assert body["answerable"] is True
    assert {"doc": "hydraulic_press_hp40_loto.md", "section": "3. Who may perform"} in body["citations"]


@needs_key
def test_refuses_off_topic(client: TestClient) -> None:
    body = client.post("/ask", json={"question": "What is the night crew shift schedule?"}).json()
    assert body["answerable"] is False
    assert body["citations"] == []
