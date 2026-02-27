"""Streamlit app: PDF upload, goals, RAG chat, progress (JSON persistence)."""
import os
import streamlit as st

from dotenv import load_dotenv
load_dotenv()

from persistence import (
    load_goals,
    save_goals,
    get_goals_list,
    get_risk_tolerance,
    set_risk_tolerance,
    add_goal,
    update_goal_progress,
    load_progress,
    get_chat_messages,
    append_chat_message,
    clear_chat_session,
)
from rag import index_uploaded_file, get_collection_count, query_docs
from groq_rag import chat_with_rag

st.set_page_config(page_title="FinPilot", page_icon="📊", layout="wide")

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "initialized" not in st.session_state:
    hist = get_chat_messages()
    st.session_state.messages = [{"role": m["role"], "content": m["content"]} for m in hist]
    st.session_state.initialized = True

# Sidebar: PDF upload, goals, risk
with st.sidebar:
    st.header("📄 Documents")
    uploaded = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    if uploaded:
        for f in uploaded:
            with st.spinner(f"Indexing {f.name}..."):
                try:
                    n = index_uploaded_file(f.read(), f.name)
                    st.success(f"✓ {f.name}: {n} chunks")
                except Exception as e:
                    st.error(f"✗ {f.name}: {e}")
    st.caption(f"Indexed chunks: **{get_collection_count()}**")

    st.divider()
    st.header("🎯 Goals & profile")
    risk_options = ["conservative", "moderate", "aggressive"]
    current_risk = get_risk_tolerance()
    risk_index = risk_options.index(current_risk) if current_risk in risk_options else 1
    risk = st.selectbox(
        "Risk tolerance",
        risk_options,
        index=risk_index,
    )
    set_risk_tolerance(risk)

    with st.expander("Add goal"):
        g_name = st.text_input("Goal name", placeholder="e.g. Emergency fund")
        g_target = st.number_input("Target amount", min_value=0.0, value=10000.0, step=500.0)
        g_current = st.number_input("Current amount", min_value=0.0, value=0.0, step=100.0)
        g_deadline = st.text_input("Deadline (optional)", placeholder="e.g. Dec 2025")
        if st.button("Add goal"):
            if g_name:
                add_goal(g_name, g_target, g_current, g_deadline)
                st.rerun()
            else:
                st.warning("Enter a goal name.")

    goals = get_goals_list()
    if goals:
        st.subheader("Your goals")
        for i, g in enumerate(goals):
            pct = (g["current_amount"] / g["target_amount"] * 100) if g["target_amount"] else 0
            st.progress(min(pct / 100, 1.0))
            st.caption(f"{g['name']}: {g['current_amount']:.0f} / {g['target_amount']:.0f} ({pct:.0f}%)")
            new_val = st.number_input(f"Update {g['name']}", key=f"goal_{i}", value=g["current_amount"], min_value=0.0, step=100.0)
            if new_val != g["current_amount"]:
                update_goal_progress(i, new_val)
                st.rerun()

# Main: Chat
st.title("📊 FinPilot")
st.caption("RAG-powered financial planning. Upload PDFs in the sidebar, then ask questions.")

if not os.environ.get("GROQ_API_KEY"):
    st.warning("Set **GROQ_API_KEY** in a `.env` file in the project root to use the chat.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask about your documents or goals..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    append_chat_message("user", prompt)

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            stream = chat_with_rag(prompt, stream=True)
            full = ""
            box = st.empty()
            for delta in stream:
                full += delta
                box.markdown(full + "▌")
            box.markdown(full)
            st.session_state.messages.append({"role": "assistant", "content": full})
            append_chat_message("assistant", full)
        except Exception as e:
            st.error(str(e))

with st.sidebar:
    st.divider()
    if st.button("Clear chat history"):
        clear_chat_session()
        st.session_state.messages = []
        st.session_state.initialized = True
        st.rerun()
