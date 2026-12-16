import os
from dotenv import load_dotenv
load_dotenv()
from langchain.agents import create_agent
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain.chat_models import init_chat_model

import streamlit as st

st.title("Blessy Chatbot App (Groq)")

if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY not found in .env. Add it and restart.")
    st.stop()

MEMORY_DB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".db")
MEMORY_DB_PATH = os.path.join(MEMORY_DB_DIR, "agent_memory.db")

os.makedirs(MEMORY_DB_DIR, exist_ok=True)
if "messages" not in st.session_state:
    st.session_state.messages = []

with SqliteSaver.from_conn_string(MEMORY_DB_PATH) as checkpointer:
    model = init_chat_model("groq:openai/gpt-oss-120b", streaming=True)

    agent = create_agent(
        model=model,
        tools=[],
        checkpointer=checkpointer,
    )

    def stream_graph_updates(user_input: str):
        assistant_response = ""
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            for chunk_tuple in agent.stream(
                {"messages": [{"role": "user", "content": user_input}]},
                {"configurable": {"thread_id": "def"}},
                stream_mode="messages",
            ):
                # LangGraph returns (AIMessageChunk, metadata)
                message_chunk, metadata = chunk_tuple

                if message_chunk.content and isinstance(message_chunk.content, str):
                    assistant_response += message_chunk.content
                    message_placeholder.markdown(assistant_response)

        st.session_state.messages.append(("assistant", assistant_response))

    # Display previous chat history
    for role, message in st.session_state.messages:
        with st.chat_message(role):
            st.markdown(message)

    prompt = st.chat_input("What is your question?")
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append(("user", prompt))

        stream_graph_updates(prompt)