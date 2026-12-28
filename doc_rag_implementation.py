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
CACHE_THRESHOLD = 0.30        # cosine distance: lower = stricter. TUNE THIS.
CACHE_TTL = 24 * 3600         # seconds before a cached answer expires
NO_CACHE_PHRASES = ["don't know", "do not know", "couldn't find", "could not find",
                    "not mentioned", "no information"]
THINK = re.compile(r"<think>.*?</think>", re.S)

cache = Chroma(collection_name="answer_cache", embedding_function=emb,
               persist_directory="chroma_db",
               collection_metadata={"hnsw:space": "cosine"})   # new collection, so no re-ingest needed

def clear_cache():
    ids = cache.get()["ids"]
    if ids:
        cache.delete(ids=ids)

def cache_lookup(state: MessagesState):
    msgs = state["messages"]
    if not CACHE_ON or len(msgs) != 1:          # only the FIRST message of a thread (see note below)
        return {}
    q = msgs[0].content.strip().lower()
    hits = cache.similarity_search_with_score(q, k=1)
    print("hits",hits)
    if hits:
        doc, dist = hits[0]
        print("Doc",doc)
        print("Dist",dist)
        age = time.time() - doc.metadata["ts"]
        log(f"cache nearest distance={dist:.3f} age={age:.0f}s")
        if dist <= CACHE_THRESHOLD and age < CACHE_TTL:
            return {"messages": [AIMessage(doc.metadata["answer"],
                                           additional_kwargs={"cached": True})]}
    return {}

def route_after_cache(state: MessagesState):
    return END if isinstance(state["messages"][-1], AIMessage) else "model"

def cache_store(state: MessagesState):
    msgs = state["messages"]
    if not CACHE_ON or sum(isinstance(m, HumanMessage) for m in msgs) != 1:
        return {}
    called = {c["name"] for m in msgs if isinstance(m, AIMessage) for c in m.tool_calls}
    answer = THINK.sub("", msgs[-1].content).strip()
    refused = any(p in answer.lower().replace("\u2019", "'") for p in NO_CACHE_PHRASES)
    if called == {"search_docs"} and answer and not refused:   # only pure doc answers
        cache.add_documents([Document(page_content=msgs[0].content.strip().lower(),
                                      metadata={"answer": answer, "ts": time.time()})])
        log("cache stored")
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


# ================= EVAL =================
LABEL = "baseline"        # rename for each experiment, e.g. "chunk=500" or "cosine"

# must = list of groups; EVERY group needs at least one of its alternatives in the answer
EVAL_SET = [
  # --- exact facts
  {"type":"fact","q":"How many days of paid annual leave do employees get?",
   "must":[["24"]], "sources":["company_policy.md"]},
  {"type":"fact","q":"How much does the Pro plan cost?",
   "must":[["8 usd","$8","8 dollar","8 per month","8/month"]], "sources":["product_faq.md"]},
  {"type":"fact","q":"How long is the password reset link valid?",
   "must":[["30 minute","30 min"]], "sources":["product_faq.md"]},
  {"type":"fact","q":"Which Python version does the project use?",
   "must":[["3.11"]], "sources":["onboarding_guide.txt"]},
  {"type":"fact","q":"How many approvals does a pull request need?",
   "must":[["2 approval","two approval","at least 2","at least two"]], "sources":["onboarding_guide.txt"]},
  # --- paraphrase (no shared keywords)
  {"type":"paraphrase","q":"What encryption protects my stored notes?",
   "must":[["aes"]], "sources":["product_faq.md"]},
  {"type":"paraphrase","q":"I forgot how to get back into my account. What should I do?",
   "must":[["forgot password","reset"]], "sources":["product_faq.md"]},
  {"type":"paraphrase","q":"When do things go live?",
   "must":[["tuesday"],["thursday"]], "sources":["onboarding_guide.txt"]},
  {"type":"paraphrase","q":"Who do I contact when production breaks, and how fast do they respond?",
   "must":[["15 minute","15 min"]], "sources":["onboarding_guide.txt"]},
  # --- multi-file
  {"type":"multi","q":"Can I work remotely, and which Python version does the project use?",
   "must":[["3 days","three days"],["3.11"]], "sources":["company_policy.md","onboarding_guide.txt"]},
  {"type":"multi","q":"How much is the Team plan, and how much are meals reimbursed on business trips?",
   "must":[["15"],["40"]], "sources":["product_faq.md","company_policy.md"]},
  # --- vague
  {"type":"vague","q":"How much does it cost?",
   "must":[["free","pro","team","$8","8 usd"]], "sources":["product_faq.md"]},
  {"type":"vague","q":"Tell me about time off.",
   "must":[["24"]], "sources":["company_policy.md"]},
  # --- out of scope: the CORRECT behavior is to refuse
  {"type":"out_of_scope","q":"What is the CEO's name?", "must":[], "sources":[]},
  {"type":"out_of_scope","q":"What is the office Wi-Fi password?", "must":[], "sources":[]},
  {"type":"out_of_scope","q":"What was Acme's revenue in 2025?", "must":[], "sources":[]},
]

REFUSE = ["don't know","do not know","not in the","no information","couldn't find",
          "could not find","not mentioned","isn't mentioned","not available","cannot find"]

def clean(t):
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    return t.replace("\u2019", "'").strip()

def matches(ans, groups):
    a = ans.lower()
    return all(any(alt in a for alt in g) for g in groups)

def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None

def fmt(v):
    return "n/a" if v is None else f"{v:.2f}"

def run_eval():
    eval_graph = builder.compile(checkpointer=InMemorySaver())   # fresh memory, no DB pollution
    rows = []
    for t in EVAL_SET:
        q, exp = t["q"], t["sources"]

        # 1) retrieval: did the right file come back in the top 4?
        srcs = [h.metadata["source"] for h in store.similarity_search(q, k=4)]
        recall = rr = None
        if exp:
            recall = all(s in srcs for s in exp)
            ranks = [srcs.index(s) + 1 for s in exp if s in srcs]
            rr = 1 / min(ranks) if ranks else 0.0

        # 2) full agent run on a brand-new thread
        t0, err, ans, searched = time.time(), None, "", False
        try:
            out = eval_graph.invoke(
                {"messages": [HumanMessage(q)]},
                {"configurable": {"thread_id": uuid.uuid4().hex}, "recursion_limit": 12})
            ans = clean(out["messages"][-1].content)
            searched = any(isinstance(m, AIMessage) and
                           any(c["name"] == "search_docs" for c in m.tool_calls)
                           for m in out["messages"])
        except Exception as e:
            err = str(e)[:120]
        secs = time.time() - t0

        # 3) grade
        if t["type"] == "out_of_scope":
            ok, cited = any(p in ans.lower() for p in REFUSE), None
        else:
            ok = matches(ans, t["must"])
            cited = all(s.lower() in ans.lower() for s in exp)

        rows.append(dict(type=t["type"], q=q, ok=ok, recall=recall, rr=rr, cited=cited,
                         searched=searched, secs=round(secs, 1), err=err,
                         ans=ans[:300], srcs=srcs))
        print(("PASS" if ok else "FAIL"), f"[{t['type']:<12}] {secs:5.1f}s  {q}")

    # ---------- summary ----------
    scores = dict(
        accuracy=mean(r["ok"] for r in rows),
        recall_at_4=mean(r["recall"] for r in rows),
        mrr=mean(r["rr"] for r in rows),
        citation=mean(r["cited"] for r in rows),
        search_rate=mean(r["searched"] for r in rows if r["type"] != "out_of_scope"),
        avg_secs=mean(r["secs"] for r in rows),
    )
    print(f"\n===== RESULTS: {LABEL} =====")
    for k, v in scores.items():
        print(f"  {k:<12} {fmt(v)}")
    print("\n  accuracy by type:")
    for ty in dict.fromkeys(r["type"] for r in rows):
        sub = [r["ok"] for r in rows if r["type"] == ty]
        print(f"    {ty:<13} {sum(sub)}/{len(sub)}")

    fails = [r for r in rows if not r["ok"]]
    if fails:
        print("\n===== FAILURES =====")
        for r in fails:
            print(f"- {r['q']}\n    retrieved: {r['srcs']}\n    answer:    {r['ans']!r}"
                  + (f"\n    error:     {r['err']}" if r["err"] else ""))

    # ---------- compare with the previous run, then save ----------
    log = Path("eval_runs.jsonl")
    if log.exists() and log.read_text().strip():
        prev = json.loads(log.read_text().strip().splitlines()[-1])
        print(f"\n===== VS PREVIOUS ({prev['label']}) =====")
        for k, v in scores.items():
            p = prev["scores"].get(k)
            if v is not None and p is not None:
                print(f"  {k:<12} {p:.2f} -> {v:.2f}  ({v - p:+.2f})")
    with log.open("a") as f:
        f.write(json.dumps(dict(ts=datetime.now().isoformat(timespec="seconds"),
                                label=LABEL, scores=scores, rows=rows)) + "\n")

if "--eval" in sys.argv:
    run_eval()
    raise SystemExit
# ================= END EVAL =================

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