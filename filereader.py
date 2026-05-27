from smolagents import CodeAgent,InferenceClientModel,tool
from openinference.instrumentation.smolagents import SmolagentsInstrumentor
from pathlib import Path
from langfuse import get_client
from collections import defaultdict

import os
import re

langfuse=get_client()

if langfuse.auth_check():
    print("Langfuse client is authenticated and ready!")
else:
    print("Authentication failed. Please check your credentials and host.")


model=InferenceClientModel(token=os.getenv("HUGGING_FACE_API"))


SESSION_STORE = {}

STOP_WORDS = {
    "the", "is", "a", "an", "and", "of", "to", "in", "on",
    "what", "why", "how", "where", "when", "are", "was",
    "were", "does", "do", "did", "for", "with", "about"
}
ALLOWED_EXTENSIONS = {".txt", ".log", ".py", ".md", ".json"}
ACTIVE_FILE_ID=None


@tool
def load_file(file_path: str, chunk_size: int = 100) -> dict:
    """
    Loads a local text file, chunks it, and builds an inverted index.

    Args:
        file_path: Path of the file
        chunk_size: Number of lines per chunk
    """
    global ACTIVE_FILE_ID

    path = Path(file_path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    file_id = str(path)

    SESSION_STORE[file_id] = {
        "chunks": {},
        "index": defaultdict(set),
        "metadata": {
            "file_path": file_id,
            "chunk_size": chunk_size,
            "total_chunks": 0,
            "total_lines": 0,
        }
    }

    current_chunk = []
    chunk_id = 1
    start_line = 1
    current_line = 0

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            current_line += 1
            clean_line = line.rstrip("\n")
            current_chunk.append(clean_line)

            words = re.findall(r"\w+", clean_line.lower())

            for word in words:
                if word not in STOP_WORDS:
                    SESSION_STORE[file_id]["index"][word].add(chunk_id)

            if len(current_chunk) == chunk_size:
                SESSION_STORE[file_id]["chunks"][chunk_id] = {
                    "start_line": start_line,
                    "end_line": current_line,
                    "content": "\n".join(current_chunk)
                }

                chunk_id += 1
                start_line = current_line + 1
                current_chunk = []

        if current_chunk:
            SESSION_STORE[file_id]["chunks"][chunk_id] = {
                "start_line": start_line,
                "end_line": current_line,
                "content": "\n".join(current_chunk)
            }

    if current_line == 0:
        raise ValueError("File is empty")

    SESSION_STORE[file_id]["metadata"]["total_chunks"] = len(
        SESSION_STORE[file_id]["chunks"]
    )
    SESSION_STORE[file_id]["metadata"]["total_lines"] = current_line
    ACTIVE_FILE_ID=file_id
    return SESSION_STORE[file_id]["metadata"]



@tool
def retrieve_context(question: str, max_chunks: int = 3) -> str:
    """
    Retrieves relevant file context based on a natural language question.

    Args:
        file_id: Session file identifier returned from load_file()
        question: User question
        max_chunks: Maximum chunks to return

    Returns:
        Relevant textual context
    """
    file_id=ACTIVE_FILE_ID

    if file_id not in SESSION_STORE:
        raise ValueError("File not loaded in session")

    # tokenize question
    words = re.findall(r"\w+", question.lower())

    # remove stop words
    query_terms = [w for w in words if w not in STOP_WORDS]

    if not query_terms:
        return "No meaningful search terms found."

    index = SESSION_STORE[file_id]["index"]
    chunks = SESSION_STORE[file_id]["chunks"]

    candidate_chunks = None

    # AND retrieval
    for term in query_terms:
        matching = index.get(term, set())

        if not matching:
            continue

        if candidate_chunks is None:
            candidate_chunks = matching.copy()
        else:
            candidate_chunks &= matching

    # fallback to OR if AND gives nothing
    if not candidate_chunks:
        candidate_chunks = set()

        for term in query_terms:
            candidate_chunks |= index.get(term, set())

    if not candidate_chunks:
        return "No relevant context found."

    # limit chunk count
    selected_chunks = sorted(candidate_chunks)[:max_chunks]

    context_blocks = []

    for chunk_id in selected_chunks:
        chunk = chunks[chunk_id]

        context_blocks.append(
            f"""
            Chunk {chunk_id}
            Lines {chunk['start_line']} - {chunk['end_line']}:
            {chunk['content']}
            """
        )
    
    compressed_contexts = []

    for block in context_blocks:
        snippet = get_context_window(block, query_terms)
        if snippet:
            return snippet

    return "no valid context found!"


def get_context_window(chunk, query, window=2):
    print("chunk Type",type(chunk))
    lines = chunk.splitlines()
    query = query.lower()
    print("query",query)

    for i, line in enumerate(lines):
        if query in line.lower():   # exact phrase match
            start = max(0, i - window)
            end = min(len(lines), i + window + 1)

            return "\n".join(lines[start:end])

    return ""


def merge_ranges(ranges):
    if not ranges:
        return []

    ranges.sort()
    merged = [ranges[0]]

    for start, end in ranges[1:]:
        last_start, last_end = merged[-1]

        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))

    return merged


agent=CodeAgent(
    tools=[load_file,retrieve_context],
    model=model,
    instructions="""
    You are a file analysis assistant.

    When answering questions about uploaded files:
    1. First call retrieve_context().
    2. Use returned context to answer.
    3. Do not invent information.
    """
)

SmolagentsInstrumentor().instrument()

load_file(r"C:\ai_agents\general_logs_1000.txt")

while True:
    query=input("ask me questions:")

    if query=="exit":
        print("byee")
        break

    result=agent.run(query)
    print(result)

