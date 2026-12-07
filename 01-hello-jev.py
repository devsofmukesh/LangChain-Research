# =========================
# Load Dependencies
# =========================

from utils import format_box
from utils import format_time
from datetime import datetime
from dotenv import load_dotenv
from langchain_core.decisions import Noul
from langchain_core.decisions import Score
from langchain_core.decisions import Choice
from langchain_typesafe import TypeSafeClassifier

# =================================
# Environment & Model Configuration
# =================================

# Load environment variables from .env file
load_dotenv()

# Initialize the TypeSafeClassifier (Local Jev on Ollama)
classifier = TypeSafeClassifier(
    base_url="http://localhost:11434", model="tev1:latest", api_key="ollama"
)

# ========================
# Example Usage
# ========================

# Measure the time taken for classification
start_time = datetime.now()

# Define the input state and questions for classification
response = classifier.invoke(
    {
        "state": (
            "The deploy failed twice and customers are seeing 500s. "
            "Can someone look now?"
        ),
        "questions": {
            "urgent": Noul(instructions="Does this need attention right now?"),
            "team": Choice(
                instructions="Which team should pick this up?",
                criteria={
                    "infra": "Deploys, availability, and on-call incidents.",
                    "billing": "Payments, invoices, and subscriptions.",
                },
            ),
            "severity": Score(
                instructions="How severe is the impact?",
                criteria=["Cosmetic.", "Degraded for some users.", "Full outage."],
            ),
        },
    }
)

# Measure the end time after classification
end_time = datetime.now()

# Print the results in a formatted box
print(format_box(f"Latency: {format_time(start_time=start_time, end_time=end_time)}"))
print(format_box(f"Urgent: {response.nouls['urgent'].noul}"))
print(format_box(f"Team: {response.choices['team'].choice} (Confidence: {response.choices['team'].confidence})"))
print(format_box(f"Severity: {response.scores['severity'].score}"))

# Take action based on the urgency score
if response.nouls['urgent'].noul > 0.8:
    print(format_box("Action: Paging the on-call engineer!"))
else:
    print(format_box("Action: Opening regular support ticket."))