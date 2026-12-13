"""Score the RAG flow on the sample handbook. Calls the real Gemini API.

    uv run python evals/run_eval.py
"""

import json
import tempfile
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from chatbot.agent import NOT_FOUND_MESSAGE, create_agent, format_passages
from chatbot.config import get_settings
from chatbot.rag import DocumentStore

HERE = Path(__file__).parent

JUDGE_PROMPT = """Is every factual claim in the answer supported by the passages?

{passages}

Answer: {answer}"""


class Verdict(BaseModel):
    faithful: bool


def main():
    settings = get_settings()
    # The free tier allows 15 requests a minute, so send about 12
    llm = ChatGoogleGenerativeAI(
        model=settings.model_name,
        google_api_key=settings.google_api_key,
        rate_limiter=InMemoryRateLimiter(requests_per_second=0.2),
    )
    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model, google_api_key=settings.google_api_key
    )
    # A throwaway store, so your own uploads do not affect the scores
    store = DocumentStore(embeddings, Path(tempfile.mkdtemp()), settings.chunk_size, settings.chunk_overlap)
    chunks = store.add_file("sample_handbook.md", (HERE / "sample_handbook.md").read_bytes())
    agent = create_agent(llm=llm, store=store, memory=InMemorySaver())
    judge = llm.with_structured_output(Verdict)

    cases = [json.loads(line) for line in (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line]
    hits, faithful, refused = [], [], []
    for number, case in enumerate(cases):
        result = agent.invoke(
            {"messages": [HumanMessage(content=case["question"])]},
            {"configurable": {"thread_id": str(number)}},
        )
        answer = str(result["messages"][-1].text)
        if case["evidence"] is None:
            ok = answer == NOT_FOUND_MESSAGE
            refused.append(ok)
        else:
            found = store.search(case["question"], settings.top_k)
            ok = any(case["evidence"] in doc.page_content for doc in found)
            hits.append(ok)
            docs = result["documents"]
            # No sources or a refusal counts against faithfulness too
            faithful.append(
                bool(docs)
                and judge.invoke(JUDGE_PROMPT.format(passages=format_passages(docs), answer=answer)).faithful
            )
            ok = ok and faithful[-1]
        print(f"{'PASS' if ok else 'FAIL'}  {case['question']}\n      {answer[:150]}")

    print(f"\n{chunks} chunks, top_k={settings.top_k}, model={settings.model_name}")
    for name, scores in [("Retrieval hit rate", hits), ("Faithful answers", faithful), ("Correct 'not found'", refused)]:
        print(f"{name}: {sum(scores)}/{len(scores)}")


if __name__ == "__main__":
    main()
