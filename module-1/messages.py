from IPython.display import Image, display
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_openrouter import ChatOpenRouter
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.prebuilt import ToolNode

llm = ChatOpenRouter(
    model="openrouter/free",
    temperature=0,
    max_tokens=1024,
    max_retries=3
)

@tool
def multiply(a: int, b: int) -> int:
    """Multiply `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    return a * b

llm_with_tools = llm.bind_tools([multiply])

def tool_calling_llm(state: MessagesState):
    """Call the LLM: it either answers directly or asks to use a tool."""
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

def route_tool_calls(state: MessagesState):
    """Route to the multiply tool if the LLM requested one, else finish."""
    last_message = state["messages"][-1]

    if getattr(last_message, "tool_calls", None):
        return "tools"

    return END

builder = StateGraph(MessagesState)
builder.add_node("tool_calling_llm", tool_calling_llm)
builder.add_node("tools", ToolNode([multiply]))

builder.add_edge(START, "tool_calling_llm")
builder.add_conditional_edges("tool_calling_llm", route_tool_calls, ["tools", END])
builder.add_edge("tools", "tool_calling_llm")

graph = builder.compile()

display(Image(graph.get_graph().draw_mermaid_png()))

messages = [HumanMessage(content="What is 21 times 2?")]
result = graph.invoke({"messages": messages})

for message in result["messages"]:
    message.pretty_print()
