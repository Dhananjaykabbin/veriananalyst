"""Web UI. Run: streamlit run app_streamlit.py"""
import pandas as pd
import streamlit as st

from veriananalyst.cli import build_agent
from veriananalyst.config import load_settings
from veriananalyst.demo import demo_questions
from veriananalyst.llm import LLMError

st.set_page_config(page_title="VeriAnalyst", layout="wide")
st.title("VeriAnalyst - self-correcting data analyst")

provider = st.sidebar.selectbox(
    "Model provider", ["auto", "anthropic", "openai", "gemini", "ollama", "demo"], index=0
)
max_attempts = st.sidebar.slider("Max correction attempts", 1, 5, 3)
if provider == "demo":
    st.sidebar.write("Sample questions:")
    for q in demo_questions():
        st.sidebar.caption(q)


@st.cache_resource(show_spinner="Building index...")
def get_agent(provider: str, max_attempts: int):
    return build_agent(load_settings(provider=provider, max_attempts=max_attempts))


question = st.text_input("Ask a question about the sample shop database",
                         value="What is the total revenue?")
if st.button("Ask", type="primary") and question.strip():
    try:
        agent = get_agent(provider, max_attempts)
    except LLMError as exc:
        st.error(f"Setup problem: {exc}")
        st.stop()
    with st.spinner("Thinking, checking, correcting..."):
        res = agent.ask(question)

    badge = {"verified": st.success, "unverified": st.warning}.get(res.status, st.error)
    badge(f"Status: {res.status}")
    st.write(res.answer)
    if res.rows:
        st.dataframe(pd.DataFrame(res.rows, columns=res.columns), width="stretch")
    for note in res.notes:
        st.caption(note)
    with st.expander(f"Correction trace ({len(res.attempts)} attempt(s))", expanded=True):
        for a in res.attempts:
            st.markdown(f"**Attempt {a.n}: {a.outcome}**")
            st.code(a.sql or "(no SQL)", language="sql")
            if a.error:
                st.warning(a.error)
            if a.verdict_ok is not None:
                st.caption(f"Auditor: {'ok' if a.verdict_ok else 'rejected'} - {a.verdict_reason}")
    with st.expander("Retrieved context"):
        st.write(res.context_ids)
