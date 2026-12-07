from operator import add
from langgraph.graph import StateGraph, START, END
from typing import Annotated, TypedDict

def node_1(state):
    return {"foo": [state["foo"][0] + 1]}

def node_2(state):
    return {"foo": [state["foo"][-1] + 1]}

def reduce_list(left: list | None, right: list | None) -> list:
    """
    Safely combine two lists, handling cases where either or both lists might be None.

    Args:
        left (list | None): The first list to combine, or None.
        right (list | None): The second list to combine, or None.
    
    Returns:
        list: A new list containing all elements from both input lists.
        If an input is None, it's treated as an empty list.
    """

    if not left:
        left = []
    if not right:
        right = []

    return left + right

class DefaultState(TypedDict):
    foo: Annotated[list[int], add]

class CustomReducerState(TypedDict):
    foo: Annotated[list[int], reduce_list]

class OverwriteState(TypedDict):
    foo: list[int]  # no reducer: every write replaces the previous value

builder = StateGraph(DefaultState)
builder.add_node("node_1", node_1)

builder.add_edge(START, "node_1")
builder.add_edge("node_1", END)

graph = builder.compile()

try:
    print(graph.invoke({"foo": None}))
except TypeError as e:
    print(f"TypeError occurred: {e}")

# Same two nodes, but built on CustomReducerState so every node's write
# is merged with the existing list instead of replacing it.
custom_builder = StateGraph(CustomReducerState)
custom_builder.add_node("node_1", node_1)
custom_builder.add_node("node_2", node_2)

custom_builder.add_edge(START, "node_1")
custom_builder.add_edge("node_1", "node_2")
custom_builder.add_edge("node_2", END)

custom_graph = custom_builder.compile()

# Stream the updates to watch the reducer fire after each node:
for chunk in custom_graph.stream({"foo": [1]}, stream_mode="updates"):
    print(chunk)

# node_1 saw [1] and wrote [2]; node_2 saw [2] and wrote [3];
# reduce_list appended each write, so all three values survive.
print(custom_graph.invoke({"foo": [1]}))  # {'foo': [1, 2, 3]}

# Without the reducer, node_2's write simply overwrites node_1's.
overwrite_builder = StateGraph(OverwriteState)
overwrite_builder.add_node("node_1", node_1)
overwrite_builder.add_node("node_2", node_2)

overwrite_builder.add_edge(START, "node_1")
overwrite_builder.add_edge("node_1", "node_2")
overwrite_builder.add_edge("node_2", END)

overwrite_graph = overwrite_builder.compile()

print(overwrite_graph.invoke({"foo": [1]}))  # {'foo': [3]}
