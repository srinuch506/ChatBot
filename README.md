# Agentic RAG Chatbot

A chat app built with LangGraph, LangChain, Google Gemini, Chroma and FastAPI. Upload documents and ask about them, or ask for the weather, the time, a calculation or a web search.

## What it shows

- **LangGraph:** a custom `StateGraph` with routing, conditional edges, a retry loop, a tool-calling loop and per-session memory
- **RAG:** loading, chunking, embeddings, a persistent vector store, relevance grading, query rewriting and citations
- **LangChain:** tools, structured output and prompt design
- **Engineering:** streaming over WebSocket, tests that need no API key, and an evaluation script

## The graph

```mermaid
flowchart TD
    START([question]) --> route
    route -->|chat| agent
    route -->|documents| retrieve
    agent <--> tools
    agent --> END([reply])
    retrieve --> grade
    grade -->|relevant| answer
    grade -->|nothing relevant| rewrite
    grade -->|out of retries| not_found
    rewrite --> retrieve
    answer --> END
    not_found --> END
```

| Node | What it does |
|------|--------------|
| `route` | Chooses between the agent and the documents, and turns a follow-up into a standalone search query |
| `agent` / `tools` | Tool-calling loop |
| `retrieve` | Hybrid search: vectors in Chroma and BM25 keywords, merged by rank |
| `grade` | Reranks the candidates and keeps up to `TOP_K` that help answer |
| `rewrite` | Tries a differently worded query, at most twice |
| `answer` | Answers from the kept chunks and cites them |
| `not_found` | Says so, without calling the model |

## Quick start

You need [uv](https://docs.astral.sh/uv/) and a [Gemini API key](https://aistudio.google.com/app/apikey).

```bash
cp .env.example .env   # add your GOOGLE_API_KEY
uv sync
uv run chatbot
```

Open <http://localhost:8000>, upload `evals/sample_handbook.md` and ask "How many days of annual leave do I get?"

## Design choices

- **A router, not retrieval as a tool.** The paths are explicit, easy to test and visible to the user. The cost is one extra model call when documents exist. With no documents, that call is skipped.
- **Grading after retrieval.** Vector search always returns its closest chunks, even when none are relevant.
- **Chunks of 1000 characters with 150 overlap.** Large enough to hold a whole policy paragraph, with overlap so a sentence on a boundary is not lost. `top_k` is 4.
- **A limit of two rewrites.** The loop always ends, and an unanswerable question costs a known number of calls.
- **Hybrid search.** Vectors match meaning, BM25 matches exact words such as codes and names. The grader then reranks, with no extra model call.
- **Web results are untrusted.** After a search, the rest of the turn can use only the calculator and the clock. This is enforced in code. Results from earlier turns are not sent to the model again.
- **Bounded history.** The model sees the last few turns, cut at a user message.
- **Background indexing.** An upload returns at once and the page shows progress.
- **No tools in the `answer` node.** Instructions hidden in a document cannot trigger a tool from there.
- **No `eval` in the calculator.** Tool arguments come from the model, so they are untrusted. The calculator walks the syntax tree and allows only arithmetic.

## Tests and evaluation

```bash
uv run pytest                    # fake models, no API key
uv run python evals/run_eval.py  # real API, takes several minutes on the free tier
```

The evaluation asks 15 questions about a fictional handbook, 12 answerable and 3 not, and reports:

- **Retrieval hit rate:** the passage holding the answer is among the retrieved chunks
- **Faithful answers:** a model judge finds every claim supported by the cited chunks
- **Correct "not found":** unanswerable questions are refused

Results with `gemini-2.5-flash` on 13 December 2026: retrieval 12/12, faithful 12/12, correct "not found" 3/3. These were measured before hybrid search and reranking were added. The handbook splits into only 6 chunks and 4 are retrieved, so the retrieval score is an easy one.

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Chat page |
| GET | `/api/documents?session_id=` | List the documents uploaded in a session |
| DELETE | `/api/sessions/{id}` | End a session and delete its documents |
| POST | `/api/documents` | Upload a PDF, TXT or Markdown file (form fields `file` and `session_id`); returns a job |
| GET | `/api/uploads/{id}` | Upload progress |
| GET | `/api/tools` | List tools |
| GET | `/api/health` | Health check |
| POST | `/api/chat` | Send a message |
| WS | `/ws/chat/{session_id}` | Chat with streaming |

The WebSocket sends `step`, `token`, `sources`, `complete`, `expired`, `typing` and `error` messages.

## Configuration

Set these in `.env`.

| Variable | Default | Description |
|----------|---------|-------------|
| `GOOGLE_API_KEY` | - | **Required** |
| `MODEL_NAME` | `gemini-3.5-flash-lite` | Chat model |
| `EMBEDDING_MODEL` | `models/gemini-embedding-001` | Embedding model |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Server address |
| `SESSION_TIMEOUT_SECONDS` | `600` | Idle time before chat memory is cleared |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Text splitting |
| `TOP_K` | `4` | Most chunks used in an answer |
| `CANDIDATE_K` | `10` | Chunks fetched before reranking |
| `HISTORY_TURNS` | `6` | User turns sent to the model |
| `MAX_REWRITES` | `2` | Query retries |
| `MAX_UPLOAD_MB` | `10` | Upload size limit |

## Project structure

```
src/chatbot/
  agent.py    LangGraph workflow and sessions
  rag.py      Loading, chunking and vector store
  tools.py    Agent tools
  main.py     FastAPI app
  config.py   Settings
templates/    Web page
tests/        Tests with fake models
evals/        Sample document, questions and scoring script
```

## Limitations

- For local use. There is no login and requests are not checked for origin. Uploaded documents belong to the session that uploaded them. Another session cannot see them.
- Chat memory and upload jobs are lost when the server restarts. Uploaded documents are deleted with their session: after the idle timeout (`SESSION_TIMEOUT_SECONDS`), on New chat, and on server start.
- Keyword search reads every chunk on each query, which suits a small local collection only.
- Scanned PDFs are not supported (no OCR).
- Documents cannot be deleted from the page. Stop the server and delete `data/` to clear them all.
- Web search scrapes DuckDuckGo and can stop working.
- The evaluation set is small, so its scores show the flow works, not how it performs on real documents.

## License

[MIT](LICENSE)
