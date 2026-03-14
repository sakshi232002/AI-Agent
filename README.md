# 🤖 AI Agent — LangChain + LangGraph + FastAPI

A full-stack AI Research Assistant built with **LangChain**, **LangGraph**, and **FastAPI**. The agent can search the web, perform calculations, and answer questions using a stateful graph architecture.

---

## 🧠 Tech Stack

| Layer | Technology |
|---|---|
| **LLM** | Groq (Llama 3.3 70B) — Free & Fast |
| **Agent Framework** | LangGraph — Stateful graph execution |
| **Tools** | LangChain — Web search + Calculator |
| **Backend** | FastAPI + Uvicorn |
| **Frontend** | HTML + CSS + Vanilla JS |
| **Web Search** | Tavily Search API |

---

## 📁 Project Structure

```
ai_agent/
├── agent.py          # LangGraph graph — nodes, edges, routing logic
├── tools.py          # LangChain tools — web search & calculator
├── state.py          # Agent state schema (shared memory)
├── main.py           # Terminal chat interface
├── server.py         # FastAPI backend server
├── index.html        # Frontend chat UI
├── requirements.txt  # Python dependencies
└── .env              # API keys (never commit this!)
```

---

## 🏗️ Architecture

```
Browser (index.html)
      ↓  HTTP POST /chat
FastAPI Server (server.py)
      ↓  invokes graph
LangGraph Agent (agent.py)
      ↓  decides action
   ┌──────────────────────┐
   │  agent_node (LLM)    │ ← thinks and decides
   │       ↓              │
   │  tool_node (Tools)   │ ← runs web search / calculator
   │       ↓              │
   │  agent_node (LLM)    │ ← reads result, gives answer
   └──────────────────────┘
      ↓  returns response
FastAPI Server
      ↑  JSON response
Browser (index.html)
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/sakshi232002/AI-Agent.git
cd AI-Agent
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Get API Keys (both free)

| Key | Where to get |
|---|---|
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) → API Keys → Create |
| `TAVILY_API_KEY` | [tavily.com](https://tavily.com) → Dashboard → Copy Key |

### 4. Create a `.env` file
```
GROQ_API_KEY=your_groq_key_here
TAVILY_API_KEY=your_tavily_key_here
```

### 5. Start the FastAPI server
```bash
# Windows (PowerShell)
python -m uvicorn server:app --reload --port 8000

# Mac / Linux
uvicorn server:app --reload --port 8000
```

### 6. Open the frontend
Double-click `index.html` in your file explorer — it opens in your browser.
The status pill will show 🟢 **SERVER ONLINE** when everything is connected.

---

## 💬 Usage

Try these example queries:

- `"What's the latest news in AI?"` → triggers **web search**
- `"Calculate 15% tip on 2400"` → triggers **calculator**
- `"What is the capital of France?"` → answered **directly**
- `"Search for gold price and calculate cost of 5 oz"` → uses **both tools**

---

## 🔄 How LangGraph Works

```
START
  ↓
[agent_node] → LLM decides: answer directly OR use a tool
  ↓
[should_continue] → checks if there are tool calls
  ↓                        ↓
[tool_node]             [END] ← final answer
  ↓
[agent_node] ← loops back with tool result
```

### Key Concepts

| Concept | Description |
|---|---|
| **StateGraph** | The main graph container |
| **AgentState** | Shared state (messages) flowing between nodes |
| **agent_node** | Calls the LLM to think and decide |
| **tool_node** | Executes the requested tool |
| **Conditional Edge** | Routes to tool or END based on LLM output |

---

## 🌐 API Endpoints

Visit `http://localhost:8000/docs` for interactive API docs.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Check if server is running |
| `POST` | `/chat` | Send a message to the agent |

### Example request:
```json
POST /chat
{
  "message": "What is the latest news in AI?"
}
```

### Example response:
```json
{
  "answer": "Here are the latest AI developments...",
  "trace": [
    { "role": "user", "content": "What is the latest news in AI?" },
    { "role": "agent", "content": "[Calling tools: tavily_search]" },
    { "role": "tool", "content": "Search results..." },
    { "role": "agent", "content": "Here are the latest AI developments..." }
  ]
}
```

---

## 🔑 Environment Variables

| Variable | Description | Required |
|---|---|---|
| `GROQ_API_KEY` | Groq API key for LLM | ✅ Yes |
| `TAVILY_API_KEY` | Tavily API key for web search | ✅ Yes |

> ⚠️ Never commit your `.env` file to GitHub. It is already added to `.gitignore`.

---

## 📦 Dependencies

```
langchain           # LLM tools and chains
langchain-groq      # Groq LLM integration
langchain-tavily    # Tavily web search tool
langchain-community # Community tools
langgraph           # Stateful agent graph
fastapi             # Backend web framework
uvicorn             # ASGI server
python-dotenv       # Load .env variables
```

---

## 📈 Future Improvements

- [ ] Add conversation memory across sessions
- [ ] Add more tools (file reader, Python REPL, weather)
- [ ] Stream responses token by token
- [ ] Add user authentication
- [ ] Deploy to cloud (Railway / Render / Vercel)
- [ ] Multi-agent support with supervisor

---

## 📄 License

MIT License — feel free to use this project for learning and personal projects.

---

## 👩‍💻 Author

Made with ❤️ for learning LangChain + LangGraph concepts.

> ⭐ If this project helped you learn, please give it a star on GitHub!