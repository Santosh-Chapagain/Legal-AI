"""
Streamlit chat UI for the Constitution of Nepal chatbot.

    $env:PYTHONPATH="src"; streamlit run src/nepal_legal_ai/ui/app.py
"""

import sqlite3
import uuid

import streamlit as st
from langchain_core.messages import HumanMessage

from nepal_legal_ai.agent.chatbot import DB_PATH, ConstitutionChatbot
from nepal_legal_ai.generation.generator import DISCLAIMER

st.set_page_config(page_title="Nepal Constitution Assistant", page_icon="⚖️")


@st.cache_resource(show_spinner="Loading models, this takes a minute...")
def load_bot():
    # loaded once and shared between page reloads, the models are slow to load
    return ConstitutionChatbot()


def new_thread_id():
    return f"chat-{uuid.uuid4().hex[:8]}"


def list_chats():
    """Saved chat ids, newest first."""
    conn = sqlite3.connect(DB_PATH)
    try:
        rows = conn.execute(
            "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC"
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []  # no chat saved yet, the table does not exist
    conn.close()
    return [row[0] for row in rows]


def get_messages(bot, thread_id):
    state = bot.graph.get_state({"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])


bot = load_bot()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = new_thread_id()

# sidebar: new chat button and past chats
with st.sidebar:
    st.title("⚖️ Nepal Constitution Assistant")
    if st.button("➕ New chat", width="stretch"):
        st.session_state.thread_id = new_thread_id()
        st.rerun()

    st.subheader("Past chats")
    for thread_id in list_chats():
        messages = get_messages(bot, thread_id)
        title = messages[0].content[:40] if messages else thread_id
        if st.button(title, key=thread_id, width="stretch"):
            st.session_state.thread_id = thread_id
            st.rerun()

    st.caption("This is legal information, not legal advice.")

# chat history of the current chat
messages = get_messages(bot, st.session_state.thread_id)
if not messages:
    st.markdown("### Ask me anything about the Constitution of Nepal")
    st.caption("For example: *What does Article 16 say?* or *How is the President elected?*")

for message in messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    else:
        with st.chat_message("assistant"):
            # the disclaimer is already shown once in the sidebar
            st.markdown(message.content.replace(DISCLAIMER, "").strip())

# new question
if question := st.chat_input("Ask about the Constitution of Nepal..."):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        # "Thinking..." shows until the first words arrive, then the answer replaces it
        placeholder = st.empty()
        placeholder.caption("Thinking...")
        placeholder.write_stream(bot.chat_stream(question, st.session_state.thread_id))
    # reload the page, the new answer is now saved in the chat history
    st.rerun()
