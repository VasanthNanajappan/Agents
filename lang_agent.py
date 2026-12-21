import operator
from typing import Annotated, TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END

model = ChatOllama(model="qwen3:8b", temperature=1)   # use a name from `ollama list`

class State(TypedDict):
    text: str
    steps: Annotated[list[str], operator.add]          # reducer from step 3

def clean(state: State) -> dict:
    return {"text": state["text"].strip().lower(), "steps": ["clean"]}

def rewrite(state: State) -> dict:                      # the LLM node
    prompt = (
        "Translate the sentence in tamil. "
        "Reply with ONLY the rewritten text, nothing else.\n\n"
        f"Text: {state['text']}"
    )
    reply = model.invoke(prompt)
    print("Rewrite-LLM",reply.content.strip())
    return {"text": reply.content.strip(), "steps": ["rewrite(llm)"]}

def translate(state:State) :
    prompt = (
        "Translate the sentence in english. "
        "Reply with ONLY the rewritten text, nothing else.\n\n"
        f"Text: {state['text']}"
    )
    reply = model.invoke(prompt)
    print("Translate-LLM",reply.content.strip())
    return {"text": reply.content.strip(), "steps": ["translate(llm)"]}    

def add_mark(state: State) -> dict:
    return {"text": state["text"] + "!!!", "steps": ["add_mark"]}

builder = StateGraph(State)
builder.add_node("clean", clean)
builder.add_node("rewrite", rewrite)
builder.add_node("add_mark", add_mark)
builder.add_node("translate",translate)

builder.add_edge(START, "clean")
builder.add_edge("clean", "rewrite")
builder.add_edge("rewrite","translate")
builder.add_edge("translate", "add_mark")
builder.add_edge("add_mark", END)

graph = builder.compile()

result = graph.invoke({"text": "Hello ", "steps": []})