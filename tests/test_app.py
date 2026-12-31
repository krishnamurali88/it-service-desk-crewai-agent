import os

os.environ.setdefault("TICKET_BACKEND", "mock")
os.environ.setdefault("GROQ_API_KEY", "test")

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.crew import AgentResult
from app.memory import ConversationMemory
from app.ticketing import TicketService, normalize_ticket


def test_normalize_ticket_defaults_and_validation():
    t = normalize_ticket("VPN: down", "desc", priority="urgent")
    assert t["priority"] == "Medium"
    assert normalize_ticket("a" * 300, "d", priority="high")["priority"] == "High"
    assert len(normalize_ticket("a" * 300, "d")["summary"]) == 255
    with pytest.raises(ValueError):
        normalize_ticket("", "d")


def test_ticket_dedupe_per_session():
    svc = TicketService(get_settings())
    t = normalize_ticket("VPN: down", "desc")
    first = svc.create(t, "s1")
    again = svc.create(t, "s1")
    assert again["ticket_id"] == first["ticket_id"] and again["duplicate"]
    assert svc.create(t, "s2")["ticket_id"] != first["ticket_id"]


def test_memory_trims_history():
    mem = ConversationMemory(get_settings())
    for i in range(10):
        mem.append("s", f"q{i}", f"a{i}")
    h = mem.history("s")
    assert len(h) == get_settings().memory_max_messages and h[-1]["content"] == "a9"


def test_chat_endpoint_and_metrics(monkeypatch):
    from app import main

    with TestClient(main.app) as client:
        assert client.get("/readyz").json()["status"] == "ready"
        monkeypatch.setattr(main.desk, "run", lambda *a, **k: AgentResult(
            "1. Restart the VPN client.", [{"name": "search_knowledge_base", "input": {"query": "vpn"}}],
            {"inputTokens": 10, "outputTokens": 5}))
        r = client.post("/chat", json={"message": "VPN broken"})
        assert r.status_code == 200 and r.json()["response"].startswith("1.")
        assert r.json()["tool_calls"][0]["name"] == "search_knowledge_base"
        assert r.json()["usage"]["inputTokens"] == 10
        sid = r.json()["session_id"]
        assert main.memory.history(sid)[0]["content"] == "VPN broken"

        def boom(*a, **k):
            raise RuntimeError("llm down")

        monkeypatch.setattr(main.desk, "run", boom)
        assert client.post("/chat", json={"message": "x"}).status_code == 500
        metrics = client.get("/metrics").text
        assert 'itsd_chat_requests_total{outcome="success"} 1.0' in metrics
        assert 'itsd_chat_requests_total{outcome="error"} 1.0' in metrics
        assert "itsd_kb_index_chunks" in metrics
