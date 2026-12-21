import json, uuid
from pathlib import Path
from datetime import datetime

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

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
    """List every saved note. Use when the user asks to see all their notes."""
    notes = load()
    if not notes:
        return "No notes saved yet."
    return "\n".join(f"[{n['id']}] ({n['created']}) {n['text']}" for n in notes)

@tool
def search_notes(query: str) -> str:
    """Search notes for a keyword. Pass ONE short keyword, not a sentence."""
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

model = ChatOllama(model="qwen3:8b", temperature=1)   # use any tool-calling model you pulled

agent = create_agent(
    model=model,
    tools=[add_note, list_notes, search_notes, delete_note],
    system_prompt=(
        f"You are a notes assistant. Today is {datetime.now():%A, %Y-%m-%d}. "
        "To remember anything, ALWAYS call add_note. "
        "To answer questions about notes, ALWAYS call search_notes or list_notes; never guess. "
        "To delete, find the id first. Reply in one or two short sentences."
    ),
    checkpointer=InMemorySaver(),
)

cfg = {"configurable": {"thread_id": "user-1"}}

def ask(text):
    result = agent.invoke({"messages": [{"role": "user", "content": text}]}, cfg)
    for m in result["messages"]:
        m.pretty_print()

ask("Remember I have a dentist appointment on Friday at 5pm")
ask("Note that the wifi password is hunter2")
ask("What appointments do I have?")
ask("Delete the wifi note")
ask("Show all my notes")