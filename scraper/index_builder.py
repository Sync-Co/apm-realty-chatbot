import os
import sys
from pathlib import Path

import tiktoken
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

# Allow running as: python scraper/index_builder.py
sys.path.insert(0, str(Path(__file__).parent.parent))
from scraper.parser import ParsedPage, parse_all_raw

load_dotenv()

CATEGORIES = ["properties", "projects", "services", "company", "contact", "legal"]
CHUNK_SIZE = 512      # tokens
CHUNK_OVERLAP = 50    # tokens
INDEX_DIR = Path("data/indexes")
EMBEDDING_MODEL = "text-embedding-3-small"

_tokenizer = tiktoken.get_encoding("cl100k_base")


def tiktoken_len(text: str) -> int:
    return len(_tokenizer.encode(text, disallowed_special=()))


def get_embeddings() -> OpenAIEmbeddings:
    if not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY not set. Run: export OPENAI_API_KEY=sk-...")
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


def pages_to_documents(pages: list[ParsedPage]) -> list[Document]:
    docs: list[Document] = []
    for page in pages:
        for i, section in enumerate(page.sections):
            # Prefix body with heading for better retrieval relevance
            content = f"[Heading: {section.heading}]\n\n{section.body}" if section.heading else section.body
            if not content.strip():
                continue
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source_url": page.url,
                        "page_title": page.title,
                        "category": page.category,
                        "section_heading": section.heading,
                        "section_index": i,
                    },
                )
            )
        # Also include contact metadata as a searchable chunk
        if page.metadata:
            import json
            meta_text = f"[Heading: Contact Details]\n\n{json.dumps(page.metadata, indent=2)}"
            docs.append(
                Document(
                    page_content=meta_text,
                    metadata={
                        "source_url": page.url,
                        "page_title": page.title,
                        "category": page.category,
                        "section_heading": "Contact Details",
                        "section_index": 9999,
                    },
                )
            )
    return docs


def chunk_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=tiktoken_len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunked = splitter.split_documents(docs)
    # Assign chunk_id
    for i, doc in enumerate(chunked):
        cat = doc.metadata.get("category", "unknown")
        doc.metadata["chunk_id"] = f"{cat}_{i:04d}"
        doc.metadata["chunk_index"] = i
    return chunked


def build_index_for_category(
    category: str,
    pages: list[ParsedPage],
    embeddings: OpenAIEmbeddings,
) -> FAISS | None:
    docs = pages_to_documents(pages)
    if not docs:
        print(f"  [SKIP] No documents for category: {category}")
        return None

    chunks = chunk_documents(docs)
    print(f"  [{category}] {len(pages)} pages -> {len(docs)} sections -> {len(chunks)} chunks")

    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


def save_index(vectorstore: FAISS, category: str) -> None:
    save_path = INDEX_DIR / category
    save_path.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(save_path))
    print(f"  Saved index: {save_path}/")


def load_index(category: str, embeddings: OpenAIEmbeddings | None = None) -> FAISS:
    if embeddings is None:
        embeddings = get_embeddings()
    load_path = INDEX_DIR / category
    return FAISS.load_local(
        str(load_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def build_all_indexes(parsed_pages: list[ParsedPage]) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    embeddings = get_embeddings()

    # Group by category
    by_category: dict[str, list[ParsedPage]] = {cat: [] for cat in CATEGORIES}
    for page in parsed_pages:
        cat = page.category if page.category in CATEGORIES else "company"
        by_category[cat].append(page)

    for cat in CATEGORIES:
        pages = by_category[cat]
        print(f"\nBuilding index: {cat} ({len(pages)} pages)")
        vectorstore = build_index_for_category(cat, pages, embeddings)
        if vectorstore:
            save_index(vectorstore, cat)
        else:
            # Create minimal placeholder index so app startup never fails
            placeholder = Document(
                page_content=f"No {cat} information available yet.",
                metadata={"source_url": "", "page_title": "", "category": cat,
                          "section_heading": "", "chunk_id": f"{cat}_0000", "chunk_index": 0},
            )
            vs = FAISS.from_documents([placeholder], embeddings)
            save_index(vs, cat)


def run_pipeline() -> None:
    print("=== Step 1: Parsing raw pages ===")
    parsed_pages = parse_all_raw()
    print(f"Total parsed: {len(parsed_pages)} pages")

    print("\n=== Step 2: Building FAISS indexes ===")
    build_all_indexes(parsed_pages)

    print("\n=== Done! ===")
    print("Indexes saved to data/indexes/")
    print("Next steps:")
    print("  git add data/indexes/")
    print("  git commit -m 'Add FAISS indexes'")
    print("  git push")


if __name__ == "__main__":
    run_pipeline()
