# from smolagents import CodeAgent,InferenceClientModel, DuckDuckGoSearchTool
# from phoenix.otel import register
# from openinference.instrumentation.smolagents import SmolagentsInstrumentor


# agent=CodeAgent(tools=[DuckDuckGoSearchTool()],model=model)

# register()
# SmolagentsInstrumentor().instrument()

# while True:
#     query=input("\n Ask me Anything?!")

#     if query=="exit":
#         print("bye")
#         break

#     result=agent.run(query)
#     print("\nAgent Result:",result)




import time
import mlflow
import os
from smolagents import CodeAgent, ToolCallingAgent, WebSearchTool, VisitWebpageTool, InferenceClientModel

# MLflow config
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("smolagent-debug")

mlflow.smolagents.autolog()  # start tracing everything below


class TracedModel:
    def __init__(self, base_model):
        self.base_model = base_model

    def __call__(self, *args, **kwargs):
        start = time.time()
        result = self.base_model(*args, **kwargs)

        mlflow.log_metric(
            "llm_latency_sec",
            time.time() - start
        )
        return result

    def __getattr__(self, name):
        return getattr(self.base_model, name)


class TimedWebSearchTool(WebSearchTool):
    def forward(self, query):
        start = time.time()
        result = super().forward(query)

        mlflow.log_metric(
            "web_search_sec",
            time.time() - start
        )
        return result


class TimedVisitTool(VisitWebpageTool):
    def forward(self, url):
        start = time.time()
        result = super().forward(url)

        mlflow.log_metric(
            "visit_page_sec",
            time.time() - start
        )
        return result


raw_model = InferenceClientModel(
    token=os.getenv("HUGGING_FACE_API")
)

model = TracedModel(raw_model)

browser = ToolCallingAgent(
    tools=[
        TimedWebSearchTool(),
        TimedVisitTool()
    ],
    model=model,
    name="search_agent",
    description="Web search helper",
)

manager = CodeAgent(
    model=model,
    tools=[],
    managed_agents=[browser],
    max_steps=4
)

with mlflow.start_run():
    start = time.time()

    result = manager.run(
        "Find the latest US GDP growth rate and estimate when it would double."
    )

    mlflow.log_metric(
        "total_runtime_sec",
        time.time() - start
    )

print(result)