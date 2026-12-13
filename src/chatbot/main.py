from contextlib import asynccontextmanager
from pathlib import Path
import jinja2
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, List
import json
import uuid

from chatbot.config import get_settings
from chatbot.agent import get_agent, touch_session
from chatbot.tools import TOOLS


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    session_id: str
    tool_calls: Optional[List[dict]] = None
    session_expired: bool = False


class ToolInfo(BaseModel):
    name: str
    description: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("Starting chatbot server...")
    yield
    # Shutdown
    print("Shutting down chatbot server...")


app = FastAPI(
    title="Gemini Chatbot",
    description="LLM-powered chatbot with FastAPI, LangGraph, and Gemini",
    version="0.1.0",
    lifespan=lifespan,
)

# Custom Jinja2 environment with disabled cache to avoid hashable dict issue
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
template_env = jinja2.Environment(
    loader=jinja2.FileSystemLoader(str(PROJECT_ROOT / "templates")),
    autoescape=True,
    cache_size=0,  # Disable cache to avoid "unhashable type: dict" error
)


def render_template(template_name: str, context: dict) -> HTMLResponse:
    """Render a template with the given context."""
    template = template_env.get_template(template_name)
    content = template.render(**context)
    return HTMLResponse(content=content)


@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    """Serve the chat interface."""
    return render_template("chat.html", {"request": request})


@app.get("/api/tools", response_model=List[ToolInfo])
async def list_tools():
    """List available tools."""
    return [
        ToolInfo(name=tool.name, description=tool.description)
        for tool in TOOLS
    ]


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat with the AI assistant."""
    agent = get_agent()
    session_id = request.session_id or str(uuid.uuid4())

    # Prepare input for the agent
    from langchain_core.messages import HumanMessage

    inputs = {"messages": [HumanMessage(content=request.message)]}

    # Run the agent
    expired = touch_session(session_id)
    config = {"configurable": {"thread_id": session_id}}
    result = await agent.ainvoke(inputs, config=config)

    # Extract the response
    messages = result["messages"]
    last_message = messages[-1]

    # Extract tool calls if any
    tool_calls = []
    # The history holds earlier turns too: only report calls made for this input
    start = max(i for i, msg in enumerate(messages) if msg.type == "human")
    for msg in messages[start:]:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls.append({
                    "name": tc["name"],
                    "args": tc["args"],
                    "id": tc["id"],
                })

    return ChatResponse(
        response=str(last_message.text),
        session_id=session_id,
        tool_calls=tool_calls if tool_calls else None,
        session_expired=expired,
    )


@app.websocket("/ws/chat/{session_id}")
async def websocket_chat(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for real-time chat."""
    await websocket.accept()
    agent = get_agent()
    config = {"configurable": {"thread_id": session_id}}

    try:
        while True:
            # Receive message from client
            data = await websocket.receive_text()
            message_data = json.loads(data)
            user_message = message_data.get("message", "")

            if touch_session(session_id):
                await websocket.send_json({"type": "expired"})

            # Send typing indicator
            await websocket.send_json({"type": "typing", "status": True})

            # Prepare input
            from langchain_core.messages import AIMessage, HumanMessage
            inputs = {"messages": [HumanMessage(content=user_message)]}

            # Stream the response
            try:
                async for chunk in agent.astream(inputs, config=config, stream_mode="messages"):
                    msg_chunk = chunk[0]
                    # Forward only the model's text: skip raw tool results, and
                    # use .text because content may be a list of blocks
                    if isinstance(msg_chunk, AIMessage) and msg_chunk.text:
                        await websocket.send_json({
                            "type": "token",
                            "content": str(msg_chunk.text),
                        })

                # Send completion
                await websocket.send_json({"type": "complete", "status": True})
            except Exception as e:
                await websocket.send_json({"type": "error", "message": str(e)})

            await websocket.send_json({"type": "typing", "status": False})

    except WebSocketDisconnect:
        print(f"Client {session_id} disconnected")
    except Exception as e:
        print(f"WebSocket error: {e}")
        await websocket.send_json({"type": "error", "message": str(e)})


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "gemini-chatbot"}


def main():
    """Entry point for running the server."""
    import uvicorn
    settings = get_settings()
    uvicorn.run(
        "chatbot.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
    )


if __name__ == "__main__":
    main()