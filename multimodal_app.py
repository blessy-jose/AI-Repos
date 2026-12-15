import base64
import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    st.error("GROQ_API_KEY not found in .env. Add it and restart.")
    st.stop()

MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

st.set_page_config(page_title="Grok Multimodal", page_icon="🖼️")
st.title("🖼️ Grok Multimodal Chat")

with st.sidebar:
    uploaded = st.file_uploader("Upload an image (optional)",
                                type=["png", "jpg", "jpeg", "webp"])
    if uploaded:
        st.image(uploaded)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []  # text only, to keep requests small

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("Ask something..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Build the request. The image, if any, is attached to the latest question.
    messages = list(st.session_state.messages)
    if uploaded:
        b64 = base64.b64encode(uploaded.getvalue()).decode()
        data_url = f"data:{uploaded.type};base64,{b64}"
        messages[-1] = {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
            {"type": "text", "text": prompt},
        ]}

    with st.chat_message("assistant"):
        try:
            stream = client.chat.completions.create(
                model=MODEL, messages=messages, stream=True)
            reply = st.write_stream(
                chunk.choices[0].delta.content or ""
                for chunk in stream if chunk.choices)
        except Exception as e:
            reply = f"Error: {e}"
            st.error(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})