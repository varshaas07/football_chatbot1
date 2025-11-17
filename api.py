import streamlit as st
from config.config import DATA_PATH
from models.llm import keyword_fallback

st.set_page_config(page_title="Football Chatbot")

st.title("⚽ Football Chatbot (Offline)")

st.write("Ask any football rule, tactic, position, or formation.")

query = st.text_input("Ask a question about football:")

if "history" not in st.session_state:
    st.session_state["history"] = []

col1, col2 = st.columns([3, 1])

with col1:
    if st.button("Ask"):
        answer = keyword_fallback(query, DATA_PATH)
        st.session_state["history"].append((query, answer))

with col2:
    if st.button("Clear"):
        st.session_state["history"] = []

st.write("### Chat History")
for q, a in reversed(st.session_state["history"]):
    st.write(f"**Q:** {q}")
    st.write(f"**A:** {a}")
    st.write("---")
