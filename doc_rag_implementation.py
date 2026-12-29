import os
from pathlib import Path
import sqlite3
import threading
import sys, time, json, re, uuid

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver
from collections import Counter
from contextlib import nullcontext
from datetime import datetime
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import AIMessage
from langfuse import get_client
from langfuse.langchain import CallbackHandler

from dotenv import load_dotenv
load_dotenv()


# os.environ["LANGFUSE_PUBLIC_KEY"] = os.getenv("LANGFUSE_PUBLIC_KEY")
# os.environ["LANGFUSE_SECRET_KEY"] = os.getenv("LANGFUSE_SECRET_KEY")
# os.environ["LANGFUSE_HOST"] = "http://localhost:3000"



DOCS = Path("docs"); DOCS.mkdir(exist_ok=True)
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
LOCK = threading.Lock()
USE_LOCK=True

def guard():
    return LOCK if USE_LOCK else nullcontext()

def log(msg):
    print(f"  [{threading.current_thread().name}] {msg}")

def safe_name(name: str) -> str:
    name = Path(name).name           
    return name if name.endswith((".txt", ".md")) else name + ".md"


# ---------- 1. Vector store (the "second layer": your documents) ----------
emb = OllamaEmbeddings(model="nomic-embed-text")
store = Chroma(collection_name="docs", embedding_function=emb,
               persist_directory="chroma_db")

# ---------- 2. Ingest once: load -> split -> embed -> store ----------
if not store.get(limit=1)["ids"]:                       # empty = first run
    docs = [Document(page_content=p.read_text(encoding="utf-8"),
                     metadata={"source": p.name})
            for p in Path("docs").glob("**/*") if p.suffix in (".txt", ".md")]
    if not docs:
        raise SystemExit("Put some .txt/.md files in the ./docs folder first.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    store.add_documents(chunks)
    print(f"Ingested {len(docs)} files -> {len(chunks)} chunks")

# ---------- 3. Retrieval tool ----------
@tool
def search_docs(query: str) -> str:
    """Search the user's documents. Use a short, specific query."""
    hits = store.similarity_search(query, k=4)
    if not hits:
        return "No relevant passages found."
    return "\n\n".join(f"[{d.metadata['source']}]\n{d.page_content}" for d in hits)

# ------------- Other tools -----------------
@tool
def add_document(name: str, text: str) -> str:
    """Add a document to the knowledge base, or replace it if the name exists.
    name is a file name like 'vpn.md'; text is the full content."""
    name = safe_name(name)
    log(f"add_document {name} - waiting for lock")
    with guard():
        log(f"add_document {name} - running")
        store.delete(where={"source": name})                 
        (DOCS / name).write_text(text, encoding="utf-8")
        chunks = splitter.split_documents(
            [Document(page_content=text, metadata={"source": name})])
        store.add_documents(chunks, ids=[f"{name}::{i}" for i in range(len(chunks))])
        clear_cache()
    return f"Added {name} ({len(chunks)} chunks)."


@tool
def delete_document(name: str) -> str:
    """Delete one document by exact file name (see list_documents)."""
    name = safe_name(name)
    log(f"delete_document {name} - waiting for lock")
    with guard():
        log(f"delete_document {name} - running")
        ids = store.get(where={"source": name})["ids"]
        if not ids:
            return f"{name} not found."
        store.delete(ids=ids)
        (DOCS / name).unlink(missing_ok=True)
        clear_cache()
    return f"Deleted {name} ({len(ids)} chunks)."


@tool
def list_documents() -> str:
    """List all documents in the knowledge base with their chunk counts."""
    log("list_documents")
    counts = Counter(m["source"] for m in store.get()["metadatas"])
    return "\n".join(f"{k} ({v} chunks)" for k, v in sorted(counts.items())) or "No documents."



tools = [search_docs,add_document,delete_document,list_documents]

llm = ChatOllama(model="qwen3:8b", temperature=0, reasoning = False).bind_tools(tools)

SYSTEM = SystemMessage(
    "You manage and answer questions about the user's documents. "
    "ALWAYS call search_docs before answering a factual question, answer only from "
    "the retrieved passages, and mention the source file name. If the passages don't "
    "contain the answer, say you don't know. "
    "Use add_document when the user gives you content to store, list_documents to "
    "show what exists, and delete_document only for documents the user names. "
    "When the user asks for several independent actions, call all the tools in one go."
)


# ---------- Semantic answer cache ----------
CACHE_ON = True
CACHE_PREFIX = ""             # try "search_query: " later (clear the cache if you change it)
CACHE_THRESHOLD = 0.30        # cosine distance: lower = stricter. TUNE THIS.
CACHE_TTL = 24 * 3600
MIN_WORDS = 2                 # "leave rules" = 2 words
NO_CACHE_PHRASES = ["don't know", "do not know", "couldn't find", "could not find",
                    "not mentioned", "no information"]
THINK = re.compile(r"<think>.*?</think>", re.S)

cache = Chroma(collection_name="answer_cache", embedding_function=emb,
               persist_directory="chroma_db",
               collection_metadata={"hnsw:space": "cosine"})

def clear_cache():
    ids = cache.get()["ids"]
    if ids:
        cache.delete(ids=ids)

# Follow-ups depend on earlier messages ("and sick leave?", "why?"), so don't cache them
FOLLOWUP = re.compile(
    r"^(and|also|then|so|what about|how about|why|what else|ok|okay|thanks|thank you)\b"
    r"|\b(it|its|that|those|them|they|this|these|he|she|above|previous|earlier|same)\b", re.I)

def is_standalone(q: str) -> bool:
    return len(q.split()) >= MIN_WORDS and not FOLLOWUP.search(q.strip())

def last_turn(msgs):
    """Return (the latest HumanMessage, all messages of the current turn)."""
    i = max(j for j, m in enumerate(msgs) if isinstance(m, HumanMessage))
    return msgs[i], msgs[i:]

def cache_lookup(state: MessagesState):
    if not CACHE_ON:
        return {}
    q_msg, _ = last_turn(state["messages"])
    q = q_msg.content.strip().lower()
    if not is_standalone(q):
        log(f"cache SKIP (not standalone): {q!r}")
        return {}
    hits = cache.similarity_search_with_score(CACHE_PREFIX + q, k=1)
    if not hits:
        log("cache EMPTY")
        return {}
    doc, dist = hits[0]
    age = time.time() - doc.metadata["ts"]
    log(f"cache nearest distance={dist:.3f} age={age:.0f}s "
        f"threshold={CACHE_THRESHOLD} matched={doc.page_content!r}")
    if dist <= CACHE_THRESHOLD and age < CACHE_TTL:
        log("cache HIT")
        return {"messages": [AIMessage(doc.metadata["answer"],
                                       additional_kwargs={"cached": True})]}
    log("cache MISS")
    return {}

def route_after_cache(state: MessagesState):
    return END if isinstance(state["messages"][-1], AIMessage) else "model"

def cache_store(state: MessagesState):
    if not CACHE_ON:
        return {}
    q_msg, turn = last_turn(state["messages"])
    q = q_msg.content.strip().lower()
    if not is_standalone(q):
        return {}
    called = {c["name"] for m in turn if isinstance(m, AIMessage) for c in m.tool_calls}
    answer = THINK.sub("", turn[-1].content).strip()
    refused = any(p in answer.lower().replace("\u2019", "'") for p in NO_CACHE_PHRASES)
    if called == {"search_docs"} and answer and not refused:
        cache.add_documents([Document(page_content=CACHE_PREFIX + q,
                                      metadata={"answer": answer, "ts": time.time()})])
        log(f"cache STORED: {q!r}")
    else:
        log(f"cache NOT stored (called={called}, refused={refused})")
    return {}



# ---------- 4. Graph ----------
def call_model(state: MessagesState):
    return {"messages": [llm.invoke([SYSTEM] + state["messages"])]}

builder = StateGraph(MessagesState)
builder.add_node("cache_lookup", cache_lookup)
builder.add_node("model", call_model)
builder.add_node("tools", ToolNode(tools))
builder.add_node("cache_store", cache_store)


builder.add_edge(START, "cache_lookup")
builder.add_conditional_edges("cache_lookup", route_after_cache, ["model", END])
builder.add_conditional_edges("model", tools_condition, {"tools": "tools", END: "cache_store"})
builder.add_edge("tools", "model")
builder.add_edge("cache_store", END)


conn = sqlite3.connect("rag_memory.db", check_same_thread=False)
graph = builder.compile(checkpointer=SqliteSaver(conn))

langfuse = get_client()
print("Langfuse connected:", langfuse.auth_check())



# ---------- 5. Terminal loop ----------
cfg = {
    "configurable": {"thread_id": "rag-2"},
    "callbacks": [CallbackHandler()],
    "metadata": {
        "langfuse_session_id": "rag-1",      # groups all turns of one conversation
        "langfuse_tags": ["chat"],
    },
}

# cfg = {
#     {"configurable": {"thread_id": uuid.uuid4().hex},
#     "recursion_limit": 12,
#     "callbacks": [CallbackHandler()],
#     "metadata": {"langfuse_tags": ["eval", LABEL]}},
# }


print("RAG agent ready. Type 'exit' to quit.")
while True:
    q = input("\nYou: ").strip()
    if q.lower() in ("exit", "quit"):
        break
    if q == "/new":
        cfg["configurable"]["thread_id"] = uuid.uuid4().hex
        print("  new conversation started")
        continue
    for chunk in graph.stream({"messages": [HumanMessage(q)]}, cfg, stream_mode="updates"):
        for node, update in chunk.items():
            if not update or "messages" not in update:      # ← add this
                continue
            msg = update["messages"][-1]
            if node == "model" and msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"  [calling] {tc['name']} {tc['args']}")
            elif node in ("model", "cache_lookup"):
                tag = " (cached)" if msg.additional_kwargs.get("cached") else ""
                print(f"\nAgent{tag}: {msg.content}")