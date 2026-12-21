from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_ollama import ChatOllama

model = ChatOllama(model="qwen3:8b", temperature=0)

from langchain.tools import tool

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    fake = {"paris": "18°C, cloudy", "tokyo": "26°C, sunny"}
    return fake.get(city.lower(), "No data for that city")

@tool
def calculate(expression: str) -> str:
    """Evaluate a basic math expression like '12 * (3 + 4)'."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "Invalid expression"
    return str(eval(expression))

agent = create_agent(
    model=model,
    tools=[get_weather, calculate],      # same tools from Step 2
    system_prompt="You are a helpful assistant. Use tools when needed. Be concise.",
    checkpointer=InMemorySaver(),
)

cfg = {"configurable": {"thread_id": "user-1"}}
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Weather in TOkyo, and what's 26 * 9 / 5 + 32?"}]},
    cfg,
)
for m in result["messages"]:
    m.pretty_print()


from pydantic import BaseModel

class WeatherReport(BaseModel):
    city: str
    temp_c: int
    summary: str

agent = create_agent(
    model=model,
    tools=[get_weather],
    response_format=WeatherReport,
)
r = agent.invoke({"messages": [{"role": "user", "content": "Weather in Paris"}]})
print(r["structured_response"])