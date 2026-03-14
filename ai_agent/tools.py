"""
tools.py — Defines the tools available to the agent.

LangChain tools are functions the LLM can choose to call.
Each tool has:
  - A name (used by the LLM to reference it)
  - A description (tells the LLM WHEN to use it)
  - Input/output handling

The LLM reads the descriptions and decides which tool fits the user's question.
"""

from langchain_core.tools import tool
from langchain_tavily import TavilySearch
# ─── Tool 1: Web Search ───────────────────────────────────────────────────────
# Tavily is a search API built for LLMs — it returns clean, structured results.
# Sign up for a free API key at https://tavily.com
# Set env var: TAVILY_API_KEY=your_key

def get_search_tool():
    """Returns a Tavily web search tool (max 3 results)."""
    return TavilySearch(
        max_results=3,
        description=(
            "Search the internet for current information. "
            "Use this when you need up-to-date facts, news, or data "
            "that you don't already know."
        )
    )


# ─── Tool 2: Calculator ───────────────────────────────────────────────────────
# A simple Python eval-based calculator.
# The @tool decorator turns a regular function into a LangChain tool.

@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result.
    Use this for any arithmetic, algebra, or numerical calculations.

    Examples:
      - "2 + 2"
      - "100 * 0.15"
      - "sqrt(144)"  ← uses Python's math module
    """
    import math
    try:
        # Safe eval with only math functions available
        allowed = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error evaluating expression: {e}"


# ─── Tool Registry ────────────────────────────────────────────────────────────
# Collect all tools into one list — this gets passed to the LLM and ToolNode.

def get_all_tools():
    """Returns all available tools for the agent."""
    return [get_search_tool(), calculator]