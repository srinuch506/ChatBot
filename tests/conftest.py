import os
import sys
import tempfile

# Set before chatbot is imported: tests never use a real key or the real data folder
os.environ["GOOGLE_API_KEY"] = "test-key"
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="chatbot-test-")

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from chatbot.agent import create_agent
from chatbot.rag import DocumentStore


class FakeLLM(GenericFakeChatModel):
    """Plays back scripted replies and scripted structured outputs."""

    structured: dict = {}

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda _: self.structured[schema.__name__].pop(0))


@pytest.fixture
def store(tmp_path):
    return DocumentStore(DeterministicFakeEmbedding(size=32), tmp_path / "db")


@pytest.fixture
def make_agent(store):
    def make(replies=(), **structured):
        llm = FakeLLM(
            messages=iter([AIMessage(content=r) if isinstance(r, str) else r for r in replies]),
            structured=structured,
        )
        return create_agent(llm=llm, store=store, memory=InMemorySaver())

    return make
