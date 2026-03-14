"""
agent.py — Builds the LangGraph agent as a stateful graph.

KEY CONCEPTS IN THIS FILE:
  - StateGraph: The main LangGraph class. You add nodes and edges to it.
  - Nodes: Python functions that take state and return updates to state.
  - Edges: Connections between nodes (can be conditional).
  - Compile: Turns the graph definition into a runnable object.

THE FLOW:
  START → agent_node → (if tool call) → tool_node → agent_node → ...
                      → (if done)     → END
"""

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from state import AgentState
from tools import get_all_tools


# ─── System Prompt ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a helpful research assistant with access to tools.

You can:
- Search the web for current information
- Do mathematical calculations

Always think step by step. If you need information you don't have, use your tools.
When you have enough information, provide a clear, concise final answer.
"""


def build_agent():
    """
    Builds and compiles the LangGraph agent graph.
    Returns a compiled graph ready to run.
    """

    # ── Step 1: Get tools ──────────────────────────────────────────────────────
    tools = get_all_tools()

    # ── Step 2: Create the LLM and bind tools to it ───────────────────────────
    # "Binding" tools means the LLM knows about them and can request to call them.
    # The LLM doesn't run the tools itself — it just outputs a "tool call request".
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    # ── Step 3: Define the Agent Node ─────────────────────────────────────────
    # This node runs the LLM. It receives the current state (messages so far)
    # and returns the LLM's response — either a final answer or a tool call.
    def agent_node(state: AgentState):
        """
        The brain of the agent. Calls the LLM with the current conversation.
        Returns either:
          - A regular AI message (final answer) → graph will go to END
          - An AI message with tool_calls → graph will go to tool_node
        """
        # Prepend the system prompt to guide the LLM's behavior
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = llm_with_tools.invoke(messages)

        # Return the response — LangGraph appends it to state["messages"]
        return {"messages": [response]}

    # ── Step 4: Define the Tool Node ──────────────────────────────────────────
    # ToolNode is a prebuilt LangGraph node that:
    #   1. Reads the tool_calls from the last AI message
    #   2. Runs each requested tool
    #   3. Returns ToolMessage(s) with the results
    tool_node = ToolNode(tools)

    # ── Step 5: Define the routing logic ──────────────────────────────────────
    # After the agent_node runs, we check: did the LLM ask to use a tool?
    # If yes → go to tool_node
    # If no  → the LLM gave a final answer → go to END
    def should_continue(state: AgentState):
        """
        Conditional edge function.
        Returns the name of the next node to visit.
        """
        last_message = state["messages"][-1]

        # If the LLM's response contains tool calls, route to tool_node
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"

        # Otherwise, the agent is done — route to END
        return "end"

    # ── Step 6: Build the graph ───────────────────────────────────────────────
    graph = StateGraph(AgentState)

    # Add nodes (name → function)
    graph.add_node("agent", agent_node)   # The LLM decision-maker
    graph.add_node("tools", tool_node)    # The tool executor

    # Set the entry point — where execution begins
    graph.set_entry_point("agent")

    # Add conditional edge from agent:
    # - calls should_continue() to decide where to go next
    # - maps return values to node names
    graph.add_conditional_edges(
        "agent",                          # From this node...
        should_continue,                  # ...call this function to decide...
        {
            "tools": "tools",             # "tools" → go to tools node
            "end": END,                   # "end"   → finish the graph
        }
    )

    # After tool_node runs, always go back to agent_node
    # (so the LLM can process the tool results and decide what to do next)
    graph.add_edge("tools", "agent")

    # ── Step 7: Compile the graph ─────────────────────────────────────────────
    # This validates the graph and returns a runnable object.
    compiled = graph.compile()
    return compiled