from smolagents import CodeAgent, InferenceClientModel, DuckDuckGoSearchTool, tool
from dotenv import load_dotenv
import os


load_dotenv() 
hf_token = os.getenv("HUGGING_FACE_API")

if not hf_token:
    raise RuntimeError("HF_TOKEN not found. Add it to your .env file: HF_TOKEN=hf_xxxx")


# 1. The LLM, served through Hugging Face Inference Providers
model = InferenceClientModel(token=hf_token,model_id="Qwen/Qwen2.5-Coder-32B-Instruct")

# 2. A custom tool: the docstring and type hints are what the LLM reads
@tool
def word_count(text: str) -> int:
    """Counts the words in a piece of text.

    Args:
        text: The text to count words in.
    """
    return len(text.split())

# 3. The agent = model + tools
agent = CodeAgent(
    tools=[DuckDuckGoSearchTool(), word_count],
    model=model,
    max_steps=6,          # safety limit on the loop
    verbosity_level=2,    # print the agent's thinking
)

# 4. Run it
result = agent.run(
    "Search for what Hugging Face is, summarize it in one sentence, "
    "then tell me how many words your summary has."
)

print(result)