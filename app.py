"""
Streamlit chat app for the SwiftPay knowledge agent (RAG + tool calling).

    streamlit run app.py          (from Gen_AI/, opens http://localhost:8501)

How Streamlit works: every click or message re-runs this whole script from top to bottom.
Anything that must survive a re-run (the conversation) is kept in st.session_state.

The role dropdown is a DEMO shortcut. In a real app the role comes from the user's login,
never from a control the user can change.
"""
import contextlib
import io
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "tool_calling"))

from agent import run_agent                                       # tool_calling/agent.py
from config import COLLECTION, EMBED_MODEL, LLM_MODEL, PROVIDER, llm_client
from tools import ROLE_TAGS, TOOL_REGISTRY

st.set_page_config(page_title="SwiftPay Knowledge Assistant", page_icon="📚")


@st.cache_resource
def get_client():
    """One API client for the whole app (OpenAI cloud or Ollama on this computer)."""
    return llm_client()


def new_conversation():
    st.session_state.history = []      # what the agent sees: messages, tool calls, tool results
    st.session_state.messages = []     # what the page shows: chat bubbles + details


if "history" not in st.session_state:
    new_conversation()

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    role = st.selectbox("Role (demo only)", list(ROLE_TAGS), on_change=new_conversation,
                        help="In a real app the role comes from your login.")
    st.caption(f"Can see: {', '.join(sorted(ROLE_TAGS[role]))}")
    use_cache = st.toggle("Use answer cache", value=True)
    st.button("New conversation", on_click=new_conversation)
    st.divider()
    st.caption(f"Provider: **{PROVIDER}**  \nLLM: **{LLM_MODEL}**  \nEmbeddings: **{EMBED_MODEL}**  \n"
               f"Collection: {COLLECTION}  \nTools: {len(TOOL_REGISTRY)}")
    if PROVIDER == "ollama":
        st.caption("Running locally on CPU: an answer can take several minutes.")

# ----------------------------------------------------------------------------- chat
st.title("SwiftPay Knowledge Assistant")
st.caption("Answers only from company documents, with sources. Try: *How many sick days do I get?* · "
           "*Who owns payments-service?* · *I stayed 3 nights in Mumbai at 5,500 a night. Am I within the limit?*")


def show_details(details: dict):
    with st.expander("How I got this answer"):
        if details["cached"]:
            st.write(f"Cache hit: {details['total_ms']} ms, no model call.")
        else:
            tools = ", ".join(f"{name} ({ms} ms)" for name, ms in details["tool_ms"].items()) or "none"
            st.write(f"Total {details['total_ms'] / 1000:.1f} s · LLM {details['llm_ms'] / 1000:.1f} s · "
                     f"tools: {tools} · {details['steps']} step(s) · "
                     f"tokens {details['usage']['input_tokens']} in / {details['usage']['output_tokens']} out")
        if details["trace"]:
            st.code(details["trace"], language="text")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("details"):
            show_details(message["details"])

question = st.chat_input("Ask about policies, SOPs, services, reports...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the documents..."):
            printed = io.StringIO()            # the agent prints Step / Tool / Arguments / Result: keep it for the expander
            with contextlib.redirect_stdout(printed):
                out = run_agent(question, role, st.session_state.history, get_client(), use_cache)
        st.markdown(out["answer"])
        details = {**{k: v for k, v in out.items() if k != "answer"}, "trace": printed.getvalue().strip()}
        show_details(details)
    st.session_state.messages.append({"role": "assistant", "content": out["answer"], "details": details})
