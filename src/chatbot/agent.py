import time
from typing import Annotated, List, Sequence
from typing_extensions import TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode

from chatbot.config import get_settings
from chatbot.tools import TOOLS


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


# Conversation history per session, held in memory (lost on server restart)
checkpointer = InMemorySaver()
_last_input: dict[str, float] = {}


def touch_session(session_id: str) -> bool:
    """Record new input for a session and drop sessions that sat idle too long.

    Returns True if this session had history that has just expired.
    """
    now = time.monotonic()
    timeout = get_settings().session_timeout_seconds
    idle = [sid for sid, seen in _last_input.items() if now - seen > timeout]
    for sid in idle:
        checkpointer.delete_thread(sid)
        del _last_input[sid]
    _last_input[session_id] = now
    return session_id in idle


def create_agent():
    """Create the LangGraph agent with tool calling capabilities."""
    settings = get_settings()

    # Initialize the Gemini model with tool binding
    from langchain_google_genai import ChatGoogleGenerativeAI

    llm = ChatGoogleGenerativeAI(
        model=settings.model_name,
        google_api_key=settings.google_api_key,
        temperature=settings.temperature,
        max_output_tokens=settings.max_tokens,
    )

    # Bind tools to the model
    llm_with_tools = llm.bind_tools(TOOLS)

    # System prompt
    system_prompt = """You are a helpful AI assistant with access to various tools.
You can:
- Get current weather for any location
- Search the web for information
- Perform mathematical calculations
- Get current time in any timezone

Use tools when appropriate to answer user questions accurately. Be concise and helpful.
Write math in plain text (for example 23 × 47), not LaTeX."""

    def call_model(state: AgentState, config: RunnableConfig) -> AgentState:
        """Call the LLM with the current state."""
        messages = state["messages"]

        # Add system message if not present
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=system_prompt)] + list(messages)

        response = llm_with_tools.invoke(messages, config=config)
        return {"messages": [response]}

    def should_continue(state: AgentState) -> str:
        """Determine if we should continue to tool execution or end."""
        messages = state["messages"]
        last_message = messages[-1]

        # If the last message has tool calls, continue to tools
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        return "end"

    # Build the graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", ToolNode(TOOLS))

    # Add edges
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "end": END,
        },
    )
    workflow.add_edge("tools", "agent")

    # Compile the graph
    app = workflow.compile(checkpointer=checkpointer)
    return app


# Create a singleton instance
_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = create_agent()
    return _agent