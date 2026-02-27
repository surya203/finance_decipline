"""Groq-powered RAG with implicit personalization (goals + risk tolerance)."""
import os
from groq import Groq

from rag import query_docs
from persistence import load_goals, get_risk_tolerance, get_goals_list

SYSTEM_PROMPT = """You are FinPilot, an AI-powered financial planning assistant. You help users set, monitor, and achieve financial goals using their uploaded documents and preferences.

Use the provided "Relevant context from user's documents" to ground your answers. If the context doesn't contain enough information, say so and give general best-practice guidance. Always cite that you are basing answers on their documents when relevant.

Keep responses clear, concise, and actionable. Do not give specific regulated financial advice (e.g., "buy this stock"); focus on planning, budgeting, and goal-setting guidance."""

MODEL = "llama-3.3-70b-versatile"


def _build_user_context() -> str:
    risk = get_risk_tolerance()
    goals = get_goals_list()
    parts = [f"Risk tolerance: {risk}."]
    if goals:
        parts.append("Current goals:")
        for g in goals:
            name = g.get("name", "")
            target = g.get("target_amount", 0)
            current = g.get("current_amount", 0)
            deadline = g.get("deadline", "") or "No deadline"
            parts.append(f"  - {name}: target {target}, current {current}, deadline {deadline}")
    return "\n".join(parts)


def _build_messages(user_query: str, rag_chunks: list[dict]) -> list[dict]:
    user_context = _build_user_context()
    context_block = "Relevant context from user's documents:\n"
    if rag_chunks:
        for i, c in enumerate(rag_chunks, 1):
            context_block += f"\n--- Chunk {i} ---\n{c.get('content', '')}\n"
    else:
        context_block += "\n(No relevant documents found. Rely on general financial best practices.)\n"

    system_content = f"{SYSTEM_PROMPT}\n\nUser profile (use to personalize answers):\n{user_context}"
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": f"{context_block}\n\nUser question: {user_query}"},
    ]


def chat_with_rag(user_query: str, top_k: int = 5, stream: bool = True):
    """Run RAG retrieval and Groq completion. Yields chunks if stream=True."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set. Add it to .env or environment.")
    client = Groq(api_key=api_key)
    chunks = query_docs(user_query, top_k=top_k)
    messages = _build_messages(user_query, chunks)
    completion = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.4,
        stream=stream,
    )
    if stream:
        for chunk in completion:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta
    else:
        return completion.choices[0].message.content
