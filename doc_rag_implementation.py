from pathlib import Path
import sqlite3

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver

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

tools = [search_docs]
llm = ChatOllama(model="qwen3:8b", temperature=0).bind_tools(tools)

SYSTEM = SystemMessage(
    "You answer questions about the user's documents. "
    "ALWAYS call search_docs before answering a factual question. "
    "Answer only from the retrieved passages and mention the source file name. "
    "If the passages don't contain the answer, say you don't know. "
    "If the first search is weak, search again with different wording."
)

# ---------- 4. Graph ----------
def call_model(state: MessagesState):
    return {"messages": [llm.invoke([SYSTEM] + state["messages"])]}

builder = StateGraph(MessagesState)
builder.add_node("model", call_model)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "model")
builder.add_conditional_edges("model", tools_condition)   # tool call -> "tools", else END
builder.add_edge("tools", "model")

conn = sqlite3.connect("rag_memory.db", check_same_thread=False)
graph = builder.compile(checkpointer=SqliteSaver(conn))

# ---------- 5. Terminal loop ----------
cfg = {"configurable": {"thread_id": "rag-1"}}
print("RAG agent ready. Type 'exit' to quit.")
while True:
    q = input("\nYou: ").strip()
    if q.lower() in ("exit", "quit"):
        break
    for chunk in graph.stream({"messages": [HumanMessage(q)]}, cfg,
                              stream_mode="updates"):
        for node, update in chunk.items():
            msg = update["messages"][-1]
            if node == "model" and msg.tool_calls:
                print(f"  [searching] {msg.tool_calls[0]['args']}")
            elif node == "model":
                print(f"\nAgent: {msg.content}")