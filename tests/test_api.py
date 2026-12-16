import sys

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import chatbot.agent
from chatbot.agent import Grade, Route

main = sys.modules["chatbot.main"]  # "chatbot.main" the attribute is the function


@pytest.fixture
def client(store, monkeypatch):
    monkeypatch.setattr(main, "get_store", lambda: store)
    return TestClient(main.app)


def test_upload_and_list(client):
    response = client.post("/api/documents", files={"file": ("..\\..\\leave.txt", b"24 days")}, data={"session_id": "s1"})
    assert response.status_code == 202
    job = client.get(f"/api/uploads/{response.json()['id']}").json()
    assert (job["name"], job["status"], job["done"], job["total"]) == ("leave.txt", "done", 1, 1)
    assert client.get("/api/documents?session_id=s1").json() == [{"name": "leave.txt", "chunks": 1}]
    assert client.get("/api/documents?session_id=s2").json() == []  # another session sees nothing


def test_upload_rejects_type_and_size(client, monkeypatch):
    assert client.post("/api/documents", files={"file": ("a.exe", b"x")}, data={"session_id": "s1"}).status_code == 400
    monkeypatch.setattr(main.get_settings(), "max_upload_mb", 0)
    assert client.post("/api/documents", files={"file": ("a.txt", b"x")}, data={"session_id": "s1"}).status_code == 413


def test_failed_upload_is_reported(client, store, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(store._store, "add_documents", fail)
    job = client.post("/api/documents", files={"file": ("a.txt", b"text")}, data={"session_id": "s1"}).json()
    status = client.get(f"/api/uploads/{job['id']}").json()
    assert status["status"] == "failed"
    assert client.get("/api/uploads/nope").status_code == 404


def test_websocket_streams_steps_answer_and_sources(client, store, make_agent, monkeypatch):
    store.add_file("leave.txt", b"Staff get 24 days of leave.", "api-test")
    # The rewrite reply must not reach the chat
    agent = make_agent(
        ["hidden rewrite", AIMessage(content="24 days.")],
        Route=[Route(destination="documents", search_query="leave")],
        Grade=[Grade(relevant=[]), Grade(relevant=[1])],
    )
    monkeypatch.setattr(main, "get_agent", lambda: agent)

    events = []
    with client.websocket_connect("/ws/chat/api-test") as ws:
        ws.send_json({"message": "How much leave?"})
        while not events or events[-1] != {"type": "typing", "status": False}:
            events.append(ws.receive_json())

    assert "".join(e["content"] for e in events if e["type"] == "token") == "24 days."
    assert [e["label"] for e in events if e["type"] == "step"] == [
        "Searching documents", "Checking results", "Nothing relevant yet",
        "Searching again: hidden rewrite", "Checking results", "Answering",
    ]
    assert {"type": "sources", "sources": ["leave.txt"]} in events
