"""
server.py — FastAPI server that connects the frontend to the LangGraph agent.

Run this with:
    uvicorn server:app --reload --port 8000

Then open index.html in your browser and it will talk to this server.

ENDPOINTS:
  POST /chat       — Send a message, get agent response
  GET  /health     — Check if server is running
"""
from dotenv import load_dotenv
load_dotenv()
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import os

from agent import build_agent

# ── App setup ────────────────────────────────────────────────────────────────
app = FastAPI(title="LangGraph Agent API", version="1.0.0")

# CORS — allows the browser (index.html) to call this server
# Without this, the browser will block the request
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # In production, set this to your frontend URL
    allow_methods=["*"],
    allow_headers=["*"],
)

# Build the agent once at startup (not on every request)
print("🤖 Building LangGraph agent...")
agent = build_agent()
print("✅ Agent ready!")


# ── Request / Response models ─────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str          # The user's message

class TraceStep(BaseModel):
    role: str             # "user", "agent", or "tool"
    content: str          # Message content

class ChatResponse(BaseModel):
    answer: str           # Final agent answer
    trace: list[TraceStep] # Full message trace for the frontend to display


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    """Health check — lets the frontend know the server is running."""
    return {"status": "ok", "message": "LangGraph Agent is running!"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Main chat endpoint.
    Receives a message, runs it through the LangGraph agent,
    and returns the final answer + full message trace.
    """
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        # Run the LangGraph agent
        initial_state = {
            "messages": [HumanMessage(content=req.message)]
        }
        final_state = agent.invoke(initial_state)

        # Extract the final answer (last message)
        final_answer = final_state["messages"][-1].content

        # Build the trace — map each message to a role
        trace = []
        for msg in final_state["messages"]:
            if isinstance(msg, HumanMessage):
                trace.append(TraceStep(role="user", content=msg.content))
            elif isinstance(msg, AIMessage):
                # If it has tool calls, show that info
                if msg.tool_calls:
                    tool_names = ", ".join(tc["name"] for tc in msg.tool_calls)
                    trace.append(TraceStep(
                        role="agent",
                        content=f"[Calling tools: {tool_names}]"
                    ))
                else:
                    trace.append(TraceStep(role="agent", content=msg.content))
            elif isinstance(msg, ToolMessage):
                trace.append(TraceStep(role="tool", content=msg.content))

        return ChatResponse(answer=final_answer, trace=trace)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))