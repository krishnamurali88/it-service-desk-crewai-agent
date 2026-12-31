"""IT Service Desk - Streamlit chat UI for the CrewAI service.

    API_URL=http://localhost:8000 streamlit run ui/app.py
"""

import os
import uuid

import requests
import streamlit as st

WELCOME = ("Hi! I'm the IT Service Desk Assistant. Tell me about your IT issue "
           "(VPN, Wi-Fi, password, email, printing...) and I'll help, or raise a ticket if needed.")

st.set_page_config(page_title="IT Service Desk", page_icon="🛠️")


def reset_chat():
    st.session_state.messages = [{"role": "assistant", "content": WELCOME}]
    st.session_state.session_id = str(uuid.uuid4())


if "messages" not in st.session_state:
    reset_chat()

with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API URL", value=os.environ.get("API_URL", "http://localhost:8000"))
    user_id = st.text_input("Your email (optional)", help="Added to tickets as the requester.")
    st.caption(f"Session: `{st.session_state.session_id}`")
    if st.button("New conversation", use_container_width=True):
        reset_chat()
        st.rerun()

st.title("🛠️ IT Service Desk")
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Describe your IT issue..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # No retries: a slow call must never create duplicate tickets.
                r = requests.post(f"{api_url.rstrip('/')}/chat", timeout=300, json={
                    "message": prompt, "session_id": st.session_state.session_id, "user_id": user_id.strip()})
                r.raise_for_status()
                body = r.json()
                answer = body["response"]
                st.session_state.session_id = body["session_id"]
            except Exception as err:
                answer = f"⚠️ Sorry, something went wrong: {err}"
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
