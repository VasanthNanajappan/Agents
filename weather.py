import os
import requests
# from smolagents import CodeAgent,InferenceClientModel,tool
from smolagents import ToolCallingAgent,InferenceClientModel,tool
from openinference.instrumentation.smolagents import SmolagentsInstrumentor
from langfuse import get_client

api=os.getenv("WEATHER_API")
os.environ["LANGFUSE_PUBLIC_KEY"] = os.getenv("LANGFUSE_PUBLIC_KEY")
os.environ["LANGFUSE_SECRET_KEY"] = os.getenv("LANGFUSE_SECRET_KEY")
os.environ["LANGFUSE_HOST"] = "http://localhost:3000"


@tool
def get_current_weather(query:str)-> dict:
    """
    Get the current weather for a city.

    Args:
        query:city name

    Return:
        Current Temperature
    """
    if not query or not query.strip():
        return "Please provide a valid city name."
    
    try:
        api=f"http://api.weatherapi.com/v1/current.json?key={api_key}&q={query}"
        response=requests.get(api)

        response.raise_for_status()
        data=response.json()

        return f"{data['current']['temp_c']}°C"
    
    except requests.RequestException as e:
        return f"Weather API error:{str(e)}"




langfuse=get_client()

if langfuse.auth_check():
    print("Langfuse client is authenticated and ready!")
else:
    print("Authentication failed. Please check your credentials and host.")


model=InferenceClientModel(model_id="Qwen/Qwen2.5-72B-Instruct",token=os.getenv("HUGGING_FACE_API"))

agent=ToolCallingAgent(
    tools=[get_current_weather],
    model=model,
    instructions="Be concise. Use tools when needed.")

SmolagentsInstrumentor().instrument()

query=input("give me a city name:")
result=agent.run(query)
print(result)
