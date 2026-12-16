import pytest


def test_add_and_search(store):
    assert store.add_file("leave.txt", b"Staff get 24 days of leave.") == 1
    assert store.list_documents() == [{"name": "leave.txt", "chunks": 1}]
    assert store.search("leave", k=4)[0].metadata["source"] == "leave.txt"


def test_reupload_replaces_old_chunks(store):
    store.add_file("a.md", b"old text")
    store.add_file("a.md", b"new text")
    assert [doc.page_content for doc in store.search("text", k=10)] == ["new text"]


def test_long_text_is_split(store):
    assert store.add_file("long.txt", b"word " * 1000) > 1


@pytest.mark.parametrize("name, data", [("a.exe", b"x"), ("empty.txt", b"  "), ("bad.pdf", b"not a pdf")])
def test_rejects_bad_files(store, name, data):
    with pytest.raises(ValueError):
        store.add_file(name, data)


def test_large_file_waits_out_the_rate_limit(store, monkeypatch):
    waits = []
    monkeypatch.setattr("chatbot.rag.time.sleep", waits.append)
    monkeypatch.setattr("chatbot.rag.BATCH_SIZE", 2)
    add = store._store.add_documents
    calls = []

    def limited(chunks, ids):
        calls.append(len(chunks))
        if len(calls) == 2:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return add(chunks, ids=ids)

    monkeypatch.setattr(store._store, "add_documents", limited)
    count = store.add_file("long.txt", b"word " * 1000)
    assert waits == [60]
    assert store.list_documents() == [{"name": "long.txt", "chunks": count}]


def test_keyword_search_finds_an_exact_code(store):
    for number in range(8):
        store.add_file(f"{number}.txt", f"General policy note number {number}.".encode())
    store.add_file("code.txt", b"Expense code ZX-481 covers travel.")
    assert "code.txt" in [doc.metadata["source"] for doc in store.search("ZX-481", 2)]



def test_files_belong_to_their_session(store):
    store.add_file("a.txt", b"Alpha policy text.", "one")
    store.add_file("a.txt", b"Beta policy text.", "two")  # same name, other session: not a replacement
    assert [doc.page_content for doc in store.search("policy", 10, "one")] == ["Alpha policy text."]
    assert store.list_documents("two") == [{"name": "a.txt", "chunks": 1}]
    assert store.search("policy", 10, "three") == []


def test_ending_a_session_deletes_its_files(store):
    store.add_file("a.txt", b"Alpha policy text.", "one")
    store.add_file("b.txt", b"Beta policy text.", "two")
    store.delete_session("one")
    assert store.list_documents("one") == []
    assert store.list_documents("two") == [{"name": "b.txt", "chunks": 1}]
    store.clear()
    assert store.list_documents("two") == []


def test_idle_session_files_expire(store, monkeypatch):
    from chatbot import agent

    store.add_file("a.txt", b"Alpha policy text.", "idle")
    monkeypatch.setattr(agent.get_settings(), "session_timeout_seconds", -1)
    agent.touch_session("idle", store)  # a session that has been seen, and is now past the timeout
    assert agent.touch_session("other", store) is False
    assert store.list_documents("idle") == []
