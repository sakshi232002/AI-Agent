"""
main.py — Entry point for the AI agent.

Run this file to interact with your agent:
  python main.py

HOW IT WORKS END-TO-END:
  1. You type a question
  2. It's wrapped in a HumanMessage and added to state
  3. LangGraph runs the graph: agent_node → (tool_node → agent_node)* → END
  4. The final AI message is printed as the answer
"""
from dotenv import load_dotenv
load_dotenv()  # loads keys from .env file automatically

import os
from langchain_core.messages import HumanMessage
from agent import build_agent


def run_agent():
    """Interactive loop to chat with the agent."""

    # ── Check for required API keys ───────────────────────────────────────────
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Missing OPENAI_API_KEY environment variable.")
        print("   Set it with: export OPENAI_API_KEY=your_key_here")
        return

    if not os.getenv("TAVILY_API_KEY"):
        print("⚠️  Missing TAVILY_API_KEY — web search will not work.")
        print("   Get a free key at https://tavily.com")
        print("   Set it with: export TAVILY_API_KEY=your_key_here\n")

    # ── Build the agent ───────────────────────────────────────────────────────
    print("🤖 Building agent graph...")
    agent = build_agent()
    print("✅ Agent ready! Type 'quit' to exit.\n")
    print("─" * 50)

    # ── Interactive chat loop ─────────────────────────────────────────────────
    while True:
        user_input = input("\nYou: ").strip()

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye! 👋")
            break

        print("\n🔄 Thinking...\n")

        # Wrap the user's text in a HumanMessage
        initial_state = {
            "messages": [HumanMessage(content=user_input)]
        }

        # Run the graph — it returns the final state with all messages
        final_state = agent.invoke(initial_state)

        # The last message in state is the agent's final answer
        final_answer = final_state["messages"][-1].content

        print(f"Agent: {final_answer}")
        print("\n─" * 50)

        # Optional: show the full message trace for learning
        show_trace = input("\n[Show full message trace? y/n]: ").strip().lower()
        if show_trace == "y":
            print("\n📋 Full message trace:")
            for i, msg in enumerate(final_state["messages"]):
                msg_type = type(msg).__name__
                content = msg.content if msg.content else "[tool call request]"
                print(f"  [{i}] {msg_type}: {content[:200]}")


if __name__ == "__main__":
    run_agent()