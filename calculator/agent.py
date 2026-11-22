import getpass
import operator
import os
from langchain.messages import AnyMessage
from langchain.messages import HumanMessage
from langchain.messages import SystemMessage
from langchain.messages import ToolMessage
from langchain_openrouter import ChatOpenRouter
from langchain.tools import tool
from openrouter.errors import UnauthorizedResponseError
from typing_extensions import TypedDict, Annotated

OPENROUTER_KEY_PREFIX = "sk-or-v1"

def _looks_like_api_key(key: str) -> bool:
    """Cheap local sanity check; only OpenRouter can tell if the key is live."""

    return key.startswith(OPENROUTER_KEY_PREFIX) and len(key) > len(OPENROUTER_KEY_PREFIX)


api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()

if not api_key:
    try:
        api_key = getpass.getpass("Enter your OpenRouter API key: ").strip()
    except (EOFError, KeyboardInterrupt):
        raise SystemExit(
            "OPENROUTER_API_KEY is not set. Export a valid key and try again:\n"
            '  export OPENROUTER_API_KEY="sk-or-v1-..."'
        )

# Write the normalized value back so the client can't pick up stray whitespace.
os.environ["OPENROUTER_API_KEY"] = api_key

if not _looks_like_api_key(api_key):
    raise SystemExit(
        "OPENROUTER_API_KEY is set but does not look like an OpenRouter key.\n"
        f'Expected a value starting with "{OPENROUTER_KEY_PREFIX}".\n'
        "Fix it and try again:\n"
        '  export OPENROUTER_API_KEY="sk-or-v1-..."'
    )

model = ChatOpenRouter(
    #model="deepseek/deepseek-v4.1-flash-1017",
    model="openrouter/free",
    temperature=0,
    max_tokens=1024,
    max_retries=3
)

# Define tools
@tool
def multiply(a: int, b: int) -> int:
    """Multiply `a` and `b`.

    Args:
        a: First int
        b: Second int
    """

    return a * b

@tool
def add(a: int, b: int) -> int:
    """Add `a` and `b`.
    
    Args:
        a: First int
        b: Second int
    """

    return a + b

@tool
def divide(a: int, b: int) -> float:
    """Divide `a` and `b`.
    
    Args:
        a: First int
        b: Second int
    """

    if b == 0:
        raise ValueError("Cannot divide by zero.")

    return a / b

@tool
def subtract(a: int, b: int) -> int:
    """Subtract `a` and `b`.
    
    Args:
        a: First int
        b: Second int
    """

    return a - b

tools = [add, multiply, divide, subtract]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(tools)

class MessageState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int

def llm_call(state: dict):
    """LLM  decides whether to call a tool or not."""

    return {
        "messages": [
            model_with_tools.invoke(
                [
                    SystemMessage(
                        content="You are a helpful assistant tasked with performing arithmetic on a set of inputs."
                    )
                ]
                + state["messages"]
            )
        ],
        "llm_calls": state.get('llm_calls', 0) + 1
    }

def tool_node(state: dict):
    """Performs the tool call"""

    result = []
    for tool_call in state["messages"][-1].tool_calls:
        name = tool_call["name"]
        tool = tools_by_name.get(name)

        if tool is None:
            result.append(
                ToolMessage(
                    content=f"Error: unknown tool {name!r}.",
                    tool_call_id=tool_call["id"],
                    status="error",
                )
            )
            continue

        try:
            observation = tool.invoke(tool_call["args"])
        except Exception as exc:
            # Surface the failure to the model instead of aborting the graph,
            # so it can correct its arguments and try again.
            result.append(
                ToolMessage(
                    content=f"Error: {type(exc).__name__}: {exc}",
                    tool_call_id=tool_call["id"],
                    status="error",
                )
            )
            continue

        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {"messages": result}

from typing import Literal
from langgraph.graph import StateGraph, START, END

def should_continue(state: MessageState) -> Literal["tool_node", END]:
    """Decide if we should continue the loop or stop based upon whether the LLM made a tool call"""

    messages = state["messages"]
    last_message = messages[-1]

    # If the LLM makes a tool call, then perform an action
    if last_message.tool_calls:
        return "tool_node"

    # Otherwise, we stop (reply to the user)
    return END

# Build workflow
agent_builder = StateGraph(MessageState)

# Add nodes
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)

# Add edges to connect nodes
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges(
    "llm_call",
    should_continue,
    ["tool_node", END]
)
agent_builder.add_edge("tool_node", "llm_call")

# Compile the agent
agent = agent_builder.compile()

def main() -> None:
    messages = [HumanMessage(content="Add 3 and 4")]
    try:
        result = agent.invoke({"messages": messages})
    except UnauthorizedResponseError:
        raise SystemExit(
            "OpenRouter rejected OPENROUTER_API_KEY (401: User not found).\n"
            "The key is revoked, expired, or belongs to a deleted account.\n"
            "Set a valid key and try again:\n"
            '  export OPENROUTER_API_KEY="sk-or-v1-..."'
        )

    for m in result["messages"]:
        m.pretty_print()

if __name__ == "__main__":
    main()
