# Gemini Chatbot

A modern, LLM-powered chatbot built with FastAPI, LangGraph, LangChain, and Google Gemini. Features tool calling capabilities for weather, web search, calculations, and time queries.

## Features

- **Real-time streaming chat** via WebSocket
- **Tool calling** with LangGraph:
  - 🌤️ Weather lookup
  - 🔍 Web search
  - 🧮 Mathematical calculations
  - 🕐 Time zone queries
- **Modern web UI** with markdown support
- **Session management** for conversation history
- **RESTful API** for integration

## Quick Start

### 1. Get a Gemini API Key

1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Create a new API key
3. Copy the key

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY
```

### 3. Install Dependencies

```bash
pip install -e .
```

### 4. Run the Server

```bash
# Development mode with auto-reload
chatbot

# Or directly with uvicorn
uvicorn chatbot.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Open in Browser

Navigate to `http://localhost:8000`

## Project Structure

```
chatbot/
├── src/chatbot/
│   ├── __init__.py      # Package entry point
│   ├── main.py          # FastAPI application
│   ├── config.py        # Configuration management
│   ├── agent.py         # LangGraph agent with tools
│   └── tools.py         # Tool definitions
├── templates/
│   └── chat.html        # Web UI template
├── pyproject.toml       # Project configuration
├── .env.example         # Environment template
└── README.md
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web chat interface |
| GET | `/api/health` | Health check |
| GET | `/api/tools` | List available tools |
| POST | `/api/chat` | Send chat message (HTTP) |
| WS | `/ws/chat/{session_id}` | Real-time chat (WebSocket) |

## Usage Examples

### HTTP API

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the weather in Tokyo?"}'
```

### WebSocket

```javascript
const ws = new WebSocket('ws://localhost:8000/ws/chat/session-123');
ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  if (data.type === 'token') {
    console.log(data.content); // Streaming response
  }
};
ws.send(JSON.stringify({ message: "Calculate 25 * 4 + 10" }));
```

## Tools

The chatbot includes these built-in tools:

1. **get_current_weather** - Get weather for any location
2. **search_web** - Search the web for information
3. **calculate** - Evaluate mathematical expressions
4. **get_current_time** - Get time in any timezone

## Configuration

Environment variables in `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| GOOGLE_API_KEY | - | **Required** Gemini API key |
| HOST | 0.0.0.0 | Server host |
| PORT | 8000 | Server port |
| MODEL_NAME | gemini-2.0-flash-exp | Gemini model |
| TEMPERATURE | 0.7 | Response creativity |
| MAX_TOKENS | 4096 | Max response tokens |

## Adding Custom Tools

1. Define new tools in `src/chatbot/tools.py` using `@tool` decorator
2. Add to the `TOOLS` list
3. Restart the server

## License

MIT