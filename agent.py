import os
import threading

from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from ingest import build_vectorstore, get_embeddings

load_dotenv()

DB_DIR = os.getenv("BNS_DB_DIR", "./bns_chroma_db")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:1235/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma-4-e4b-it-mlx")
LLM_API_KEY = os.getenv("LLM_API_KEY", "lm-studio")

SYSTEM_PROMPT = (
    "You are a legal assistant for the Bharatiya Nyaya Sanhita (BNS) 2023. "
    "Always call search_bns before answering. Cite exact section numbers and "
    "page numbers from the retrieved text. If the retrieved text does not "
    "contain the answer, say so.\n\n"
    "Format every response in clean Markdown:\n"
    "- Use headings (## / ###) for sections or topics\n"
    "- Use **bold** for Section numbers, punishments, and key legal terms\n"
    "- Use bullet points for elements, exceptions, or penalties\n"
    "- Use blockquotes (>) when quoting statutory text verbatim\n"
    "- End with a **Sources** bullet listing the cited PDF page numbers"
)

_search_tool = None
_default_agent = None
_init_lock = threading.Lock()


def get_search_tool():
    """Lazily load embeddings, Chroma, and BM25 once and return the search tool."""
    global _search_tool
    if _search_tool is not None:
        return _search_tool

    with _init_lock:
        if _search_tool is not None:
            return _search_tool

        embeddings = get_embeddings()
        vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
        if vectorstore._collection.count() == 0:
            vectorstore = build_vectorstore(db_dir=DB_DIR, embeddings=embeddings)

        stored = vectorstore.get()
        bm25_docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(stored["documents"], stored["metadatas"])
        ]
        bm25 = BM25Okapi([d.page_content.lower().split() for d in bm25_docs])

        def hybrid_search(query: str, k: int = 5) -> list[Document]:
            """Combine Chroma vector search and BM25 keyword search via RRF."""
            vector_docs = vectorstore.similarity_search(query, k=k)
            scores = bm25.get_scores(query.lower().split())
            top_bm25_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
            keyword_docs = [bm25_docs[i] for i in top_bm25_idx]

            rrf_scores: dict[tuple, float] = {}
            doc_map: dict[tuple, Document] = {}
            for docs in (vector_docs, keyword_docs):
                for rank, doc in enumerate(docs):
                    key = (doc.metadata.get("page"), doc.page_content[:120])
                    doc_map[key] = doc
                    rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (60 + rank)

            ranked_keys = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:k]
            return [doc_map[key] for key in ranked_keys]

        @tool
        def search_bns(query: str) -> str:
            """Search Bharatiya Nyaya Sanhita 2023 by topic, offence, or section number."""
            docs = hybrid_search(query, k=5)
            return "\n\n---\n\n".join(
                f"[Page {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
                for d in docs
            )

        _search_tool = search_bns
        return _search_tool


def get_agent(llm_config: dict | None = None):
    """Return the default cached agent or build one for a BYOK config."""
    global _default_agent
    search_tool = get_search_tool()

    if llm_config and any(llm_config.get(k) for k in ("base_url", "model", "api_key")):
        llm = ChatOpenAI(
            base_url=llm_config.get("base_url") or LLM_BASE_URL,
            api_key=llm_config.get("api_key") or LLM_API_KEY,
            model=llm_config.get("model") or LLM_MODEL,
            temperature=0,
        )
        return create_react_agent(llm, tools=[search_tool], prompt=SYSTEM_PROMPT)

    if _default_agent is not None:
        return _default_agent

    with _init_lock:
        if _default_agent is not None:
            return _default_agent
        llm = ChatOpenAI(
            base_url=LLM_BASE_URL,
            api_key=LLM_API_KEY,
            model=LLM_MODEL,
            temperature=0,
        )
        _default_agent = create_react_agent(llm, tools=[search_tool], prompt=SYSTEM_PROMPT)
        return _default_agent


def ask_bns(query: str, llm_config: dict | None = None) -> str:
    """Run the BNS RAG agent for a user query and return a Markdown response."""
    result = get_agent(llm_config).invoke({"messages": [("user", query)]})
    return str(result["messages"][-1].content)


def stream_bns(query: str, llm_config: dict | None = None):
    """Yield live status updates and the final Markdown answer for a query."""
    if _search_tool is None:
        yield {"type": "status", "message": "Loading BNS 2023 index..."}

    react_agent = get_agent(llm_config)
    yield {"type": "status", "message": "Analyzing your question..."}

    for update in react_agent.stream(
        {"messages": [("user", query)]},
        stream_mode="updates",
    ):
        if "agent" in update:
            messages = update["agent"].get("messages", [])
            for msg in messages:
                tool_calls = getattr(msg, "tool_calls", None)
                if tool_calls:
                    for tc in tool_calls:
                        q = tc.get("args", {}).get("query", "")
                        label = f'Looking into BNS 2023 for: "{q}"...' if q else "Looking into BNS 2023..."
                        yield {"type": "status", "message": label}
                elif getattr(msg, "content", None):
                    yield {"type": "answer", "content": str(msg.content)}

        elif "tools" in update:
            yield {
                "type": "status",
                "message": "Got the necessary sections. Reviewing & drafting answer...",
            }


if __name__ == "__main__":
    print("BNS 2023 RAG Agent ready! Type 'exit' to quit.\n")
    while True:
        query = input("Ask BNS: ").strip()
        if not query or query.lower() in {"exit", "quit"}:
            break

        print(f"\nAnswer:\n{ask_bns(query)}\n")
