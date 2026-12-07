from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState, StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import HumanMessage, SystemMessage

# Load .env (LangSmith agent addressing) so a plain `python react.py`
# traces to lg -> local.
load_dotenv()

def add(a: int, b: int) -> int:
    """Add `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    return a + b

def multiply(a: int, b: int) -> int:
    """Multiply `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    
    return a * b

def divide(a: int, b: int) -> int:
    """Multiply `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    if b == 0:
        return 0
    
    return a / b

llm = ChatOpenRouter(
    model="openrouter/free",
    temperature=0,
    max_tokens=1024,
    max_retries=3
)

tools = [add, multiply, divide]
llm_with_tools = llm.bind_tools(tools)

sys_msg = SystemMessage(content="You are a helpful assistant tasked with performing arithmetic on a set of inputs.")

def assistant(state: MessagesState):
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}

builder = StateGraph(MessagesState)

builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "assistant")
builder.add_conditional_edges(
    "assistant",
    # If the latest message (result) from assistant is a tool call -> tools_condition routes to tools
    # If the latest message (result) from assistant is not a tool call -> tools_condition routes to END
    tools_condition
)

builder.add_edge("tools", "assistant")

memory = MemorySaver()
react_graph_memory = builder.compile(checkpointer=memory)

config = {"configurable": {"thread_id": 1}}

if __name__ == "__main__":
    messages = [HumanMessage(content="What is 3 multiplied by 4, plus 10, then divided by 2?")]
    messages = react_graph_memory.invoke({"messages": messages}, config)

    messages = [HumanMessage(content="Divide that by 2")]
    messages = react_graph_memory.invoke({"messages": messages}, config)
    
    for m in messages["messages"]:
        m.pretty_print()
