# FinPilot — RAG-based financial planning demo

Demo app: **smart financial planning** using PDFs (RAG), Groq LLM, and implicit personalization (goals + risk tolerance). Data is stored in local JSON and ChromaDB.

## Setup

```bash
cd finance_decipline
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set your Groq API key:

```
GROQ_API_KEY=your_key_here
```

Get a key at [console.groq.com](https://console.groq.com/).

## Run

```bash
streamlit run app.py
```

- **Sidebar:** Upload PDFs (they are chunked, embedded, and stored in ChromaDB). Set risk tolerance and add/update goals.
- **Main:** Chat with the assistant; answers are grounded in your PDFs and tailored to your goals and risk profile.

## Project layout

| File / folder      | Role |
|--------------------|------|
| `app.py`           | Streamlit UI (upload, goals, chat) |
| `groq_rag.py`      | Groq chat + RAG retrieval + user-context personalization |
| `rag.py`           | PDF load/chunk/embed, ChromaDB indexing and query |
| `persistence.py`   | JSON for goals, progress, chat history |
| `data/`            | `goals.json`, `progress.json`, `chat_history.json`, `uploads/`, `chroma_db/` |

## Notes

- **Development only:** No production server or auth; all state is local files.
- **Embeddings:** Local `sentence-transformers` (all-MiniLM-L6-v2); no extra API for embeddings.
- **Personalization:** Implicit via system prompt (goals + risk tolerance); no RL training.
