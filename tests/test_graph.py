from langchain_core.messages import AIMessage, HumanMessage

from chatbot.agent import NOT_FOUND_MESSAGE, Grade, Route

DOCUMENTS = Route(destination="documents", search_query="leave days")


def run(agent, text="How much leave?", thread="t"):
    return agent.invoke({"messages": [HumanMessage(content=text)]}, {"configurable": {"thread_id": thread}})


def visited(agent, text="How much leave?"):
    config = {"configurable": {"thread_id": "v"}}
    updates = agent.stream({"messages": [HumanMessage(content=text)]}, config, stream_mode="updates")
    return [node for update in updates for node in update]


def test_without_documents_goes_straight_to_the_agent(make_agent):
    assert visited(make_agent(["hello"])) == ["route", "agent"]


def test_agent_calls_a_tool(make_agent):
    call = AIMessage(content="", tool_calls=[{"name": "calculate", "args": {"expression": "2+2"}, "id": "1"}])
    result = run(make_agent([call, "It is 4."]))
    assert result["messages"][-2].content == "Result: 4"
    assert result["messages"][-1].content == "It is 4."


def test_relevant_chunks_are_answered(store, make_agent):
    store.add_file("leave.txt", b"Staff get 24 days of leave.")
    agent = make_agent(["24 days [leave.txt]"], Route=[DOCUMENTS], Grade=[Grade(relevant=[1])])
    assert visited(agent) == ["route", "retrieve", "grade", "answer"]


def test_rewrites_then_gives_up(store, make_agent):
    store.add_file("leave.txt", b"Staff get 24 days of leave.")
    agent = make_agent(["query two", "query three"], Route=[DOCUMENTS], Grade=[Grade(relevant=[])] * 3)
    result = run(agent)
    assert result["rewrites"] == 2
    assert result["query"] == "query three"
    assert result["messages"][-1].content == NOT_FOUND_MESSAGE


def test_turn_state_is_reset(store, make_agent):
    store.add_file("leave.txt", b"Staff get 24 days of leave.")
    agent = make_agent(
        ["24 days", "You're welcome."],
        Route=[DOCUMENTS, Route(destination="chat")],
        Grade=[Grade(relevant=[1])],
    )
    assert run(agent)["documents"]
    second = run(agent, "thanks")
    assert second["documents"] == []
    assert len(second["messages"]) == 4  # history is kept
