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
llm_verify = st.sidebar.checkbox("Enable LLM auditor (verify)", value=True)
llm_answer = st.sidebar.checkbox(
    "Use LLM to phrase answer", value=False, help="Off = instant exact summary (saves 1 LLM call)."
)

if provider == "demo":
    st.sidebar.write("Sample questions:")
    for q in demo_questions():
        st.sidebar.caption(q)


@st.cache_resource(show_spinner="Initializing agent...")
def get_agent(provider: str, max_attempts: int, llm_verify: bool, llm_answer: bool):
    settings = load_settings(
        provider=provider,
        max_attempts=max_attempts,
        llm_verify=llm_verify,
        llm_answer=llm_answer,
    )
    return build_agent(settings)


if st.sidebar.button("Clear query cache"):
    try:
        get_agent(provider, max_attempts, llm_verify, llm_answer).clear_cache()
        st.sidebar.success("Cache cleared.")
    except LLMError:
        pass

question = st.text_input(
    "Ask a question about the sample shop database", value="What is the total revenue?"
)
if st.button("Ask", type="primary") and question.strip():
    try:
        agent = get_agent(provider, max_attempts, llm_verify, llm_answer)
    except LLMError as exc:
        st.error(f"Setup problem: {exc}")
        st.stop()
    with st.spinner("Thinking, checking, correcting..."):
        res = agent.ask(question)

    badge = {"verified": st.success, "unverified": st.warning}.get(res.status, st.error)
    badge(f"Status: {res.status}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total time", f"{res.total_ms:.0f} ms")
    m2.metric("LLM calls", str(res.llm_calls), delta=f"{res.llm_ms:.0f} ms" if res.llm_calls else "cached")
    m3.metric("SQL time", f"{res.sql_ms:.1f} ms")
    m4.metric("Cache", "Hit" if res.cache_hit else "Miss")

    st.write(res.answer)
    if res.rows:
        st.dataframe(pd.DataFrame(res.rows, columns=res.columns), width="stretch")
    for note in res.notes:
        st.caption(note)
    with st.expander(f"Correction trace ({len(res.attempts)} attempt(s))", expanded=True):
        for a in res.attempts:
            st.markdown(f"**Attempt {a.n}: {a.outcome}** ({a.elapsed_ms:.0f} ms)")
            st.code(a.sql or "(no SQL)", language="sql")
            if a.error:
                st.warning(a.error)
            if a.verdict_ok is not None:
                st.caption(f"Auditor: {'ok' if a.verdict_ok else 'rejected'} - {a.verdict_reason}")
    with st.expander("Retrieved context & runtime"):
        st.write(f"Provider: `{res.provider}` | Model: `{res.model or 'n/a'}` | Context: {res.context_ids}")
