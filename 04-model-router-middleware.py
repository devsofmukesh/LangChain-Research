# =========================
# Load Dependencies
# =========================

from utils import format_box
from utils import format_time
from datetime import datetime
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_typesafe import TypeSafeClassifier
from langchain.agents.middleware import ModelChoice
from langchain.agents.middleware import ModelRouterMiddleware


# =================================
# Environment & Model Configuration
# =================================

# Load environment variables from .env file
load_dotenv()

# Initialize the TypeSafeClassifier (Local Jev on Ollama)
classifier = TypeSafeClassifier(
    base_url="http://localhost:11434", model="tev1:latest", api_key="ollama"
)

# Initialize the router: Jev picks the fast or powerful model per request
router = ModelRouterMiddleware(
    choices={
        "fast": ModelChoice(
            model="ollama:llama3.1:8b",
            criteria="Direct lookups, short factual answers, and small localized edits.",
        ),
        "powerful": ModelChoice(
            model="ollama:glm-4.7-flash",
            criteria="Multi-step reasoning, architecture, and high-stakes decisions.",
        ),
    },
    instructions="Choose the least costly model that can complete the task well.",
    classifier=classifier,
)

# Initialize the agent with a placeholder model; the router picks the real one
agent = create_agent("ollama:llama3.1:8b", middleware=[router])

# ========================
# Example Usage
# ========================

# Define the tasks to route
TASKS = [
    "What is the capital of Australia? Answer in one word.",
    "We're migrating a monolith with a 2TB Postgres database to microservices "
    "with zero downtime. Propose a phased plan and call out the two riskiest steps.",
]

if __name__ == "__main__":
    for task in TASKS:
        # Measure the time taken for routing and answering
        start_time = datetime.now()

        # Invoke the agent with the task
        result = agent.invoke({"messages": [{"role": "user", "content": task}]})

        # Measure the end time after the agent responds
        end_time = datetime.now()

        # The full ChoiceAnswer lives in state
        route = result["model_route"]
        reply = result["messages"][-1]

        # Truncate long answers for display
        answer = f"{reply.text[:160]!r}{'…' if len(reply.text) > 160 else ''}"

        # Print the results in a formatted box
        print(format_box(f"Latency: {format_time(start_time=start_time, end_time=end_time)}"))
        print(format_box(f"Task: {task!r}"))
        print(format_box(f"Jev: {route.choice} (Confidence: {route.confidence:.3f})"))
        print(format_box(f"Model: {reply.response_metadata.get('model_name')}"))
        print(format_box(f"Answer: {answer}"))
