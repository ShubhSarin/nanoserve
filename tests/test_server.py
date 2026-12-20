import json

import pytest
from fastapi.testclient import TestClient

from nano_serve.server import app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("NANOSERVE_MOCK", "1")
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize("speculative", [True, False])
def test_stream(client, speculative):
    assert "Launch 3 Concurrent Streams" in client.get("/").text
    body = dict(messages=[dict(role="user", content="Explain prefix caching.")],
                stream=True, max_tokens=8, use_speculative=speculative)
    response = client.post("/v1/chat/completions", json=body)
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [line.removeprefix("data: ") for line in response.iter_lines() if line]
    assert events.pop() == "[DONE]"
    chunks = [json.loads(event) for event in events]
    assert chunks.pop()["choices"][0]["finish_reason"] == "length"
    assert len(chunks) == 8
    assert all(chunk["choices"][0]["delta"]["content"] for chunk in chunks)
    sources = {chunk["nano_serve"]["source"] for chunk in chunks}
    assert sources == ({"draft", "target"} if speculative else {"paged"})
    state = client.get("/debug/kv_state").json()
    assert state["used_count"] == 0
    assert any(block["status"] == "warm" for block in state["blocks"])


def test_shared_prefix_and_cancellation(client):
    runtime = app.state.runtime
    streams = []
    from nano_serve.server import Completion

    for i in range(3):
        body = Completion(messages=[dict(role="user", content="x" * 48 + str(i))])
        ids = runtime.encode([body.messages[0].model_dump()])
        sid = runtime.reserve(len(ids) + body.max_tokens)
        tokens = runtime.generate(sid, ids, body)
        streams.append((sid, tokens))
        next(tokens)
    state = client.get("/debug/kv_state").json()
    assert state["shared_count"] == 3
    assert state["blocks"][0]["seq_ids"] == [1, 2, 3]
    assert state["prefix_hits"] == 6
    for sid, tokens in streams:
        runtime.release(sid, tokens)
    assert client.get("/debug/kv_state").json()["used_count"] == 0
