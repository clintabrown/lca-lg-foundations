import sqlite3
from langchain_core.messages import SystemMessage, HumanMessage, RemoveMessage
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import MessagesState, StateGraph, START, END

db_path = "state_db/example.db"
conn = sqlite3.connect(db_path, check_same_thread=False)

class State(MessagesState):
    summary: str

model = ChatOpenRouter(
    model="openrouter/free",
    temperature=0
)

def call_node(state: State):
    summary = state.get("summary", "")

    if summary:
        system_message = f"Summary of conversation earlier: {summary}"
        messages = [SystemMessage(content=system_message)] + state["messages"]
    else:
        messages = state["messages"]

    response = model.invoke(messages)

    return {"messages": response}

def summarise_conversation(state: State):
    summary = state.get("summary", "")

    if summary:
        summary_message = (
            f"This is the summary of the conversation to date: {summary}\n\n"
            "Extend the summary by taking into account the new messages above:"
        )
    else:
        summary_message = "Create a summary of the message above:"

    messages = state["messages"] + [HumanMessage(content=summary_message)]
    response = model.invoke(messages)

    delete_messages = [RemoveMessage(id=m.id) for m in state["messages"][:-2]]
    return {"summary": response.content, "messages": delete_messages}

def should_continue(state: State):
    messages = state["messages"]

    if len(messages) > 3:
        return "summarise_conversation"

    return END

workflow = StateGraph(State)
workflow.add_node("conversation", call_node)
workflow.add_node(summarise_conversation)

workflow.add_edge(START, "conversation")
workflow.add_conditional_edges("conversation", should_continue)
workflow.add_edge("summarise_conversation", END)

memory = SqliteSaver(conn)
graph = workflow.compile(checkpointer=memory)

config = {"configurable": {"thread_id": 1}}

input_message = HumanMessage(content="Hi! I'm Lance")
output = graph.invoke({"messages": input_message}, config)
for m in output["messages"][-1:]:
    m.pretty_print()

input_message = HumanMessage(content="What's my name?")
output = graph.invoke({"messages": input_message}, config)
for m in output["messages"][-1:]:
    m.pretty_print()

input_message = HumanMessage(content="I like the 49ers!")
output = graph.invoke({"messages": input_message}, config)
for m in output["messages"][-1:]:
    m.pretty_print()

graph.get_state(config).values.get("summary", "")

input_message = HumanMessage(content="I like Nick Bosa - isn't he the highest paid defensive player?")
output = graph.invoke({"messages": input_message}, config)
for m in output["messages"][-1:]:
    m.pretty_print()

graph.get_state(config).values.get("summary", "")

config = {"configurable": {"thread_id": 1}}
graph_state = graph.get[state(config)]
graph_state
