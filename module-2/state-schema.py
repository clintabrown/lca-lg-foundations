import random
from dotenv import load_dotenv
from typing import Literal
from pydantic import BaseModel, field_validator, ValidationError
from langgraph.graph import StateGraph, START, END

# Load .env (LangSmith agent addressing) so a plain `python react.py`
# traces to lg -> local.
load_dotenv()

class PydanticState(BaseModel):
    name: str
    mood: Literal["happy", "sad"] = "happy"

    @field_validator("mood")
    def validate_mood(cls, value):
        if value not in ["happy", "sad"]:
            raise ValueError("Each mood must be 'happy' or 'sad'.")
        return value

def node_1(state):
    return {"name": state.name + " is... "}

def node_2(state):
    return {"mood": "happy"}

def node_3(state):
    return {"mood": "sad"}

def decide_mood(state) -> Literal["node_2", "node_3"]:
    if random.random() < 0.5:
        return "node_2"

    return "node_3"

builder = StateGraph(PydanticState)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_node("node_3", node_3)

builder.add_edge(START, "node_1")
builder.add_conditional_edges("node_1", decide_mood)
builder.add_edge("node_2", END)
builder.add_edge("node_3", END)

graph = builder.compile()

try:
  state = PydanticState(name="Clint",mood="happy")
  graph.invoke(state)
except ValidationError as e:
    print("Validation error: ", e)
