# =========================
# Load Dependencies
# =========================

from utils import format_box
from utils import format_time
from datetime import datetime
from dotenv import load_dotenv
from langchain_typesafe import Noul
from langchain_typesafe import Choice
from langchain_core.messages import AIMessage
from langchain_core.messages import HumanMessage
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
# State & Questions
# ========================

# Define the state: a refund policy and a conversation history
STATE = {
    "refund_policy": (
        "Full refund within 14 days of purchase. After 14 days, refunds only "
        "for verified outages longer than 24 hours."
    ),
    "conversation": [
        HumanMessage("I bought the Pro plan 3 weeks ago."),
        AIMessage("Thanks for being a customer! How can I help?"),
        HumanMessage(
            "The service was down for two full days last week. I want a refund."
        ),
    ],
}

# Define the questions, referencing state keys by name
QUESTIONS = {
    "eligible": Noul(
        instructions="Is the customer eligible under `refund_policy`, per `conversation`?"
    ),
    "next_step": Choice(
        instructions="What should the agent do next, given `conversation`?",
        criteria={
            "issue_refund": "Clearly qualifies; process it.",
            "verify_outage": "Check outage records before deciding.",
            "decline": "Clearly does not qualify.",
            "ask_for_details": "Key facts (dates, order id) are missing.",
        },
    ),
}

# ========================
# Example Usage
# ========================

# Measure the time taken for classification
start_time = datetime.now()

# Classify the state against the questions
response = classifier.invoke({"state": STATE, "questions": QUESTIONS})

# Measure the end time after classification
end_time = datetime.now()

# Extract the next-step answer from the response
step = response.choices["next_step"]

# Print the results in a formatted box
print(format_box(f"Latency: {format_time(start_time=start_time, end_time=end_time)}"))
print(format_box(f"Eligible: {response.nouls['eligible'].noul:.2f}"))
print(format_box(f"Next Step: {step.choice} (Confidence: {step.confidence:.2f})"))

# Likely eligible, but the policy needs a *verified* outage → verify first
