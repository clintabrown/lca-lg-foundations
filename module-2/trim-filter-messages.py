import os, getpass
from pprint import pprint
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_openrouter import ChatOpenRouter
from langgraph.graph import MessagesState, StateGraph, START, END

def _set_env(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")

if os.environ.get("LANGSMITH_GATEWAY", "").lower() not in ("", "false", "0", "no") and not os.environ.get("OPENAI_API_BASE"):
    if not os.environ.get("LANGSMITH_GATEWAY_API_KEY"):
        _set_env("LANGSMITH_API_KEY")
else:
    _set_env("OPENROUTER_API_KEY")

llm = ChatOpenRouter(
    model="openrouter/free",
)

def filter_messages(state: MessagesState):
    # Delete all but the 2 most recent messages
    delete_messages = [RemoveMessage(id=m.id) for m in state["messages"][:-2]]
    return {"messages": delete_messages}

messages = [AIMessage("Hi.", name="Bot", id="1")]
messages.append(HumanMessage("Hi.", name="Lance", id="2"))
messages.append(AIMessage(f"So you said you were researching ocean mammals?", name="Bot", id="3"))
messages.append(HumanMessage(f"Yes, I know about whales. But what others should I learn about?", name="Lance", id="4"))

# Node
def chat_model_node(state: MessagesState):
    return {"messages": llm.invoke(state["messages"])}

# Build graph
builder = StateGraph(MessagesState)
builder.add_node("filter", filter_messages)
builder.add_node("chat_model", chat_model_node)
builder.add_edge(START, "filter")
builder.add_edge("filter", "chat_model")
builder.add_edge("chat_model", END)
graph = builder.compile()

output = graph.invoke({'messages': messages})
for m in output['messages']:
    m.pretty_print()
