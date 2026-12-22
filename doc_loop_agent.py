import json, uuid
import sqlite3
from pathlib import Path
from datetime import datetime

from langchain.tools import tool
from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver


# ---------- tools (same as your notes agent) ----------
NOTES_FILE = Path("notes.json")

def load():
    return json.loads(NOTES_FILE.read_text()) if NOTES_FILE.exists() else []

def save(notes):
    NOTES_FILE.write_text(json.dumps(notes, indent=2))

@tool
def add_note(text: str) -> str:
    """Save a new note. Use when the user wants to remember or jot down something."""
    notes = load()
    note = {"id": uuid.uuid4().hex[:6], "text": text.strip(),
            "created": datetime.now().strftime("%Y-%m-%d %H:%M")}
    notes.append(note)
    save(notes)
    return f"Saved note {note['id']}: {note['text']}"

@tool
def list_notes() -> str:
    """List every saved note."""
    notes = load()
    if not notes:
        return "No notes saved yet."
    return "\n".join(f"[{n['id']}] ({n['created']}) {n['text']}" for n in notes)

@tool
def search_notes(query: str) -> str:
    """Search notes for ONE short keyword."""
    hits = [n for n in load() if query.lower() in n["text"].lower()]
    if not hits:
        return f"No notes matching '{query}'."
    return "\n".join(f"[{n['id']}] ({n['created']}) {n['text']}" for n in hits)

@tool
def delete_note(note_id: str) -> str:
    """Delete a note by its 6-character id. Find the id with list_notes or search_notes first."""
    notes = load()
    remaining = [n for n in notes if n["id"] != note_id.strip()]
    if len(remaining) == len(notes):
        return f"No note with id '{note_id}'."
    save(remaining)
    return f"Deleted note {note_id}."

tools = [add_note, list_notes, search_notes, delete_note]

# ---------- model ----------
model = ChatOllama(model="qwen3:8b", temperature=5).bind_tools(tools)   # name from `ollama list`


SYSTEM = SystemMessage(content=(
    "You are a notes assistant. "
    "To remember anything, ALWAYS call add_note. "
    "To answer questions about notes, ALWAYS call search_notes or list_notes; never guess. "
    "To delete, find the id first. After tool results, reply in one or two short sentences."
))

# ---------- nodes ----------
def call_model(state: MessagesState) -> dict:
    reply = model.invoke([SYSTEM] + state["messages"])   # system prompt added here, not stored in state
    return {"messages": [reply]}                         # add_message reducer appends it

tool_node = ToolNode(tools)                              # runs the tool calls in the last AI message

# ---------- graph ----------
builder = StateGraph(MessagesState)
builder.add_node("model", call_model)
builder.add_node("tools", tool_node)

builder.add_edge(START, "model")
builder.add_conditional_edges("model", tools_condition)  # → "tools" if tool calls, else END
builder.add_edge("tools", "model")                       # the loop


conn = sqlite3.connect("memory.db", check_same_thread=False)   # file is created next to your script
checkpointer = SqliteSaver(conn)

graph = builder.compile(checkpointer=checkpointer)

# ---------- run (interactive terminal) ----------
cfg = {"configurable": {"thread_id": "user-1"}}

def ask(text: str, trace: bool = False) -> None:
    final = None
    for chunk in graph.stream({"messages": [("user", text)]}, cfg, stream_mode="updates"):
        for node, update in chunk.items():
            for m in update["messages"]:
                if trace:
                    print(f"--- node: {node}")
                    m.pretty_print()
                elif node == "tools":
                    print(f"  [tool result] {m.content}")          # compact tool activity
                elif getattr(m, "tool_calls", None):
                    for tc in m.tool_calls:
                        print(f"  [tool call] {tc['name']}({tc['args']})")
                else:
                    final = m.content
    if final and not trace:
        print(f"agent> {final}\n")

def main() -> None:
    trace = False
    print("Notes agent ready. Commands: /trace (toggle full trace), /new (new conversation), exit\n")
    global cfg
    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break

        if not user:
            continue
        if user.lower() in {"exit", "quit"}:
            print("bye")
            break
        if user == "/trace":
            trace = not trace
            print(f"trace {'on' if trace else 'off'}\n")
            continue
        if user == "/new":
            cfg = {"configurable": {"thread_id": uuid.uuid4().hex[:8]}}   # fresh memory
            print("started a new conversation\n")
            continue
        if user == "/history":
            msgs = graph.get_state(cfg).values.get("messages", [])
            print(f"{len(msgs)} messages in this thread")
            for m in msgs[-6:]:                      # last few only
                print(f"  {m.type}: {str(m.content)[:80]}")
            print()
            continue
        if user == "/checkpoints":
            for i, snap in enumerate(graph.get_state_history(cfg)):
                n = len(snap.values.get("messages", []))
                print(f"  #{i}  messages={n}  next={snap.next}")
                if i >= 9:
                    break
            print()
            continue
        
        try:
            ask(user, trace)
        except Exception as e:                      # e.g. Ollama not running, model missing
            print(f"error: {type(e).__name__}: {e}\n")

if __name__ == "__main__":
    main()