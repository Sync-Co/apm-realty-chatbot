import os
from pathlib import Path

import streamlit as st

# ── Page config must be first Streamlit call ──────────────────────────────────
st.set_page_config(
    page_title="APM Realty Makers — AI Assistant",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Resolve API key: Streamlit secrets (Cloud) → env var (local) ──────────────
def _resolve_api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("OPENAI_API_KEY", "")
        except Exception:
            pass
    return key

api_key = _resolve_api_key()
if api_key:
    os.environ["OPENAI_API_KEY"] = api_key

# ── Startup: verify FAISS indexes exist before loading anything ───────────────
CATEGORIES = ["properties", "projects", "services", "company", "contact", "legal"]
missing = [c for c in CATEGORIES if not (Path("data/indexes") / c / "index.faiss").exists()]
if missing:
    st.error(
        f"Missing FAISS indexes for: {', '.join(missing)}.\n\n"
        "Run the scraper and index builder locally, then commit `data/indexes/` to GitHub:\n"
        "```\n"
        "pip install -r requirements-scraper.txt\n"
        "python -m playwright install chromium\n"
        "python scraper/scraper.py\n"
        "python scraper/index_builder.py\n"
        "git add data/indexes/ && git commit -m 'Add FAISS indexes' && git push\n"
        "```"
    )
    st.stop()

if not api_key:
    st.error(
        "OpenAI API key not found.\n\n"
        "**Local**: Create a `.env` file with `OPENAI_API_KEY=sk-...`\n\n"
        "**Streamlit Cloud**: Add `OPENAI_API_KEY` in the Secrets panel."
    )
    st.stop()

# ── Lazy imports (after key is set) ──────────────────────────────────────────
from langchain_core.messages import HumanMessage  # noqa: E402

from agents.orchestrator import GRAPH  # noqa: E402
from agents.state import AgentState  # noqa: E402
from agents.tools import load_retriever  # noqa: E402

SAMPLE_QUESTIONS = [
    "What are APM's NRI property management services?",
    "Show me ongoing real estate projects",
    "How can I contact APM Realty Makers?",
    "What does the land development service include?",
    "Tell me about the company background and vision",
    "What is APM's privacy policy?",
]

WELCOME_MESSAGE = (
    "Welcome to **APM Realty Makers AI Assistant**! 🏢\n\n"
    "I can help you with:\n"
    "- 🏠 **Property listings** and availability\n"
    "- 🏗️ **Ongoing & completed projects**\n"
    "- 🛠️ **Services** (NRI management, buy/sell, land development, advisory)\n"
    "- 🏢 **Company information** and background\n"
    "- 📞 **Contact details** and office location\n"
    "- 📄 **Legal** policies and compliance\n\n"
    "How can I help you today?"
)


@st.cache_resource(show_spinner="Loading AI knowledge base...")
def warm_up_indexes() -> None:
    for cat in CATEGORIES:
        try:
            load_retriever(cat)
        except Exception as e:
            st.warning(f"Could not load index for '{cat}': {e}")


def get_response(user_input: str) -> str:
    initial_state = AgentState(
        messages=[HumanMessage(content=user_input)],
        user_query=user_input,
        intent_categories=[],
        specialist_outputs={},
        final_response="",
        next_agent="",
        routing_complete=False,
    )
    try:
        result = GRAPH.invoke(initial_state)
        return result.get("final_response") or "I couldn't find an answer. Please try rephrasing."
    except Exception as exc:
        error = str(exc)
        if "RateLimitError" in error or "rate_limit" in error.lower():
            return "I'm experiencing high demand right now. Please try again in a moment."
        if "AuthenticationError" in error or "Incorrect API key" in error:
            return "Authentication error — please check the OpenAI API key configuration."
        return f"An error occurred: {error[:120]}. Please try rephrasing your question."


def render_chat() -> None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])


def process_input(prompt: str) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base and generating response..."):
            response = get_response(prompt)
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})


# ── Initialize session state ──────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": WELCOME_MESSAGE}]

# Warm up retrievers once per process
warm_up_indexes()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image(
        "https://apmrealtymakers.com/favicon.ico",
        width=48,
    )
    st.title("APM Realty Makers")
    st.caption("AI-powered property assistant")
    st.divider()

    st.subheader("Quick questions")
    for question in SAMPLE_QUESTIONS:
        if st.button(question, key=f"sample_{question}", use_container_width=True):
            st.session_state["pending_question"] = question

    st.divider()
    st.caption("Powered by GPT-4o · FAISS · LangGraph")

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = [{"role": "assistant", "content": WELCOME_MESSAGE}]
        st.rerun()

# ── Main chat area ────────────────────────────────────────────────────────────
st.title("APM Realty Makers — Property AI Assistant")

render_chat()

# Handle sidebar quick-question clicks
if "pending_question" in st.session_state:
    q = st.session_state.pop("pending_question")
    process_input(q)
    st.rerun()

# Chat input
if prompt := st.chat_input("Ask about properties, projects, services, or contact..."):
    process_input(prompt)
