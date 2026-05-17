import os
from functools import lru_cache
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.tools import Tool
from langchain_openai import OpenAIEmbeddings

CATEGORIES = ["properties", "projects", "services", "company", "contact", "legal"]
INDEX_DIR = Path("data/indexes")
RETRIEVAL_K = 4

TOOL_DESCRIPTIONS: dict[str, str] = {
    "properties": (
        "Search APM Realty Makers property listings. Use this for queries about "
        "residential/commercial properties, BHK types, property availability, pricing, "
        "and locations of specific units for sale or rent."
    ),
    "projects": (
        "Search APM Realty Makers real estate projects. Use this for queries about "
        "ongoing or completed projects, project amenities, timelines, locations, "
        "and construction status."
    ),
    "services": (
        "Search APM Realty Makers services. Use this for queries about NRI/HNI property "
        "management, buy and sell properties, land development, and real estate advisory services."
    ),
    "company": (
        "Search APM Realty Makers company information. Use this for queries about the "
        "company background, team, vision, statistics, client testimonials, and general "
        "information about who APM is."
    ),
    "contact": (
        "Search APM Realty Makers contact information. Use this for queries about phone "
        "numbers, email addresses, office address, and how to get in touch with APM."
    ),
    "legal": (
        "Search APM Realty Makers legal documents. Use this for queries about the privacy "
        "policy, terms and conditions, refund policy, and legal compliance information."
    ),
}


def _resolve_api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        try:
            import streamlit as st
            key = st.secrets.get("OPENAI_API_KEY", "")
        except Exception:
            pass
    return key


@lru_cache(maxsize=1)
def _get_embeddings() -> OpenAIEmbeddings:
    api_key = _resolve_api_key()
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set.")
    return OpenAIEmbeddings(model="text-embedding-3-small")


@lru_cache(maxsize=len(CATEGORIES))
def load_retriever(category: str):
    embeddings = _get_embeddings()
    index_path = INDEX_DIR / category
    if not (index_path / "index.faiss").exists():
        raise FileNotFoundError(
            f"FAISS index not found: {index_path}. "
            "Run: python scraper/index_builder.py"
        )
    vectorstore = FAISS.load_local(
        str(index_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})


def format_retrieved_docs(docs: list[Document]) -> str:
    parts: list[str] = []
    for doc in docs:
        source = doc.metadata.get("source_url", "")
        heading = doc.metadata.get("section_heading", "")
        header = f"SOURCE: {source}" + (f" | {heading}" if heading else "")
        parts.append(f"{header}\n{doc.page_content}")
    return "\n---\n".join(parts)


def make_retriever_tool(category: str) -> Tool:
    def search_fn(query: str) -> str:
        retriever = load_retriever(category)
        docs = retriever.invoke(query)
        if not docs:
            return f"No relevant information found in the {category} knowledge base."
        return format_retrieved_docs(docs)

    return Tool(
        name=f"search_{category}",
        func=search_fn,
        description=TOOL_DESCRIPTIONS[category],
    )


# Pre-built tool instances — imported by specialists.py
TOOLS: dict[str, Tool] = {cat: make_retriever_tool(cat) for cat in CATEGORIES}
