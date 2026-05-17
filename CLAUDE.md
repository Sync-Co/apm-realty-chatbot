# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

RAG-powered chatbot for APM Realty Makers (Hyderabad real estate company). Playwright scrapes the website → BeautifulSoup parses into sections → FAISS vectorizes per category → LangGraph multi-agent orchestrator routes queries → Streamlit UI.

**Critical deployment constraint**: Playwright cannot run on Streamlit Community Cloud. The scraper runs locally; FAISS indexes are committed to GitHub; the deployed app only loads pre-built indexes.

## Commands

### Setup (one-time)
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-scraper.txt
python -m playwright install chromium
```

### Scrape and rebuild indexes (run locally after site changes)
```bash
python scraper/scraper.py                 # crawls site -> data/raw/*.json
python scraper/index_builder.py           # parses + embeds -> data/indexes/
```

### Test a single URL without full crawl
```bash
python scraper/scraper.py --test-url "https://apmrealtymakers.com/about-us"
```

### Run the chatbot
```bash
streamlit run app.py              # opens http://localhost:8501
```

### Spot-check FAISS retrieval
```bash
PYTHONPATH=. python -c "
from dotenv import load_dotenv; load_dotenv()
from agents.tools import load_retriever
docs = load_retriever('contact').invoke('phone number')
for d in docs: print(d.metadata['section_heading'], '|', d.page_content[:80])
"
```

### Test the full LangGraph pipeline end-to-end
```bash
PYTHONPATH=. python -c "
from dotenv import load_dotenv; load_dotenv()
from langchain_core.messages import HumanMessage
from agents.orchestrator import GRAPH
from agents.state import AgentState
result = GRAPH.invoke(AgentState(messages=[HumanMessage(content='How do I contact APM?')], user_query='How do I contact APM?', intent_categories=[], specialist_outputs={}, final_response='', next_agent='', routing_complete=False))
print(result['intent_categories'], result['final_response'][:200])
"
```

## Environment variables

`OPENAI_API_KEY` is the only required secret. Resolution order:
1. `.env` file (local dev, loaded via `python-dotenv`)
2. `.streamlit/secrets.toml` (local Streamlit)
3. Streamlit Cloud Secrets panel (production)

## Architecture

### Data flow
```
scraper/scraper.py  →  data/raw/*.json
       ↓
scraper/parser.py  (called by index_builder)
       ↓
scraper/index_builder.py  →  data/indexes/{category}/index.faiss + index.pkl
       ↓
agents/tools.py  →  lru_cached FAISS retrievers
       ↓
agents/specialists.py  →  6 ReAct agents (one per category)
       ↓
agents/orchestrator.py  →  LangGraph supervisor graph
       ↓
app.py  →  Streamlit chat UI
```

### Six content categories
`properties`, `projects`, `services`, `company`, `contact`, `legal` — each has its own FAISS index, retriever tool (`search_{category}`), specialist agent, and system prompt.

### LangGraph graph topology
```
supervisor_node
    ↓  (conditional edge: Send API fan-out)
[properties_node, services_node, ...]  — run in PARALLEL
    ↓  (all edges -> aggregator)
aggregator_node  →  END
```

- **supervisor**: Calls GPT-4o with a classification prompt → returns `{"intent_categories": [...]}`. Falls back to `["company"]`.
- **specialist nodes**: Each invokes a cached ReAct agent, returns only `{"specialist_outputs": {category: answer}}` (delta, not full state — required for parallel fan-out correctness).
- **aggregator**: If single specialist, returns answer directly. If multiple, GPT-4o synthesizes.

### Why `specialist_outputs` uses `Annotated[dict, _merge_dicts]`
Parallel `Send` branches each write a different key to `specialist_outputs`. The `_merge_dicts` reducer in `agents/state.py` merges these safely. Without it, LangGraph raises `InvalidUpdateError` for concurrent writes to a `LastValue` channel.

### FAISS indexes
Stored in `data/indexes/{category}/` as `index.faiss` + `index.pkl` (LangChain format). Loaded with `allow_dangerous_deserialization=True` (required by LangChain ≥0.2). Total size ≈ 3 MB for this site.

Chunks use `text-embedding-3-small` (1536-dim), 512-token chunks with 50-token overlap via tiktoken `cl100k_base`. Each chunk is prefixed with its section heading for better retrieval relevance.

### Streamlit app startup sequence
1. Resolve API key (secrets → env var)
2. Check all 6 `data/indexes/{cat}/index.faiss` exist — stop with helpful error if missing
3. Import agents (lazy, after key is confirmed)
4. `@st.cache_resource` warms all FAISS retrievers once per process

### Key constants across files
| Constant | Value | Where |
|---|---|---|
| `CATEGORIES` | 6-item list | all agent files + index_builder |
| `CHUNK_SIZE` | 512 tokens | index_builder.py |
| `RETRIEVAL_K` | 4 | tools.py |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | index_builder.py |
| LLM | `gpt-4o`, temperature=0 | specialists.py, orchestrator.py |

## What is and isn't committed to git
- **Committed**: `data/indexes/` (FAISS binary files needed by deployed app)
- **Gitignored**: `data/raw/` (large raw HTML), `.env`, `.streamlit/secrets.toml`

## Deployment (Streamlit Community Cloud)
Push repo with `data/indexes/` to GitHub → connect on share.streamlit.io → add `OPENAI_API_KEY` in Secrets panel.
