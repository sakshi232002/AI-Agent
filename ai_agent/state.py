"""
state.py — Defines the shared state that flows through the LangGraph graph.

In LangGraph, every node reads from and writes to this state.
Think of it as the agent's "working memory" during a run.
"""

from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
import operator


class AgentState(TypedDict):
    """
    The state shared across all nodes in the graph.

    - messages: A list of chat messages (HumanMessage, AIMessage, ToolMessage).
      The `Annotated[..., operator.add]` means each node APPENDS to this list
      rather than replacing it — so we keep the full conversation history.
    """
    messages: Annotated[list[BaseMessage], operator.add]