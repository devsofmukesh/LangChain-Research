# =========================
# Load Dependencies
# =========================

from utils import format_box
from utils import format_time
from datetime import datetime
from dotenv import load_dotenv
from langchain_typesafe import Noul
from langchain_typesafe import Score
from langchain_typesafe import Choice
from langchain_typesafe import NoulCriteria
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
# Questions & Input
# ========================

# Define the three typed questions: Choice, Noul, and Score
QUESTIONS = {
    # Choice: unordered labels. "other" is the escape hatch.
    "department": Choice(
        instructions="Which team should handle this ticket?",
        criteria={
            "billing": "Payments, invoices, refunds, or subscription changes.",
            "technical": "Bugs, errors, outages, or integration failures.",
            "sales": "Pricing, plans, or purchasing questions.",
            "other": "None of the above.",
        },
    ),
    # Noul: yes/no. `criteria` sharpens what yes and no mean.
    "urgent": Noul(
        instructions="Does this ticket require a response within the hour?",
        criteria=NoulCriteria(
            true="The customer is blocked or losing money right now.",
            false="The issue is annoying but the customer can keep working.",
        ),
    ),
    # Score: ordered levels, numbered from 0.
    "frustration": Score(
        instructions="How frustrated does the customer appear?",
        criteria=[
            "Calm and neutral.",
            "Concerned but civil.",
            "Angry or using strong language.",
        ],
    ),
}

# Define the support ticket to classify
TICKET = (
    "Stripe has failed to connect for three days and I can't take payments. "
    "I've emailed twice with no answer. Fix it now or I'm cancelling."
)

# ========================
# Example Usage
# ========================

# Measure the time taken for classification
start_time = datetime.now()

# Answer all three questions in one parallel call
response = classifier.invoke({"state": TICKET, "questions": QUESTIONS})

# Measure the end time after classification
end_time = datetime.now()

# Extract the individual answers from the response
department = response.choices["department"]
urgent = response.nouls["urgent"]
frustration = response.scores["frustration"]


def format_probabilities(probs: dict) -> str:
    """Format a probability distribution as 'label=0.00' pairs."""

    # Join each label and its probability with two spaces
    return "  ".join(f"{k}={v:.2f}" for k, v in probs.items())


# Print the results in a formatted box
print(format_box(f"Latency: {format_time(start_time=start_time, end_time=end_time)}"))
print(format_box(f"Ticket: {TICKET!r}"))
print(
    format_box(
        f"Choice (department): {department.choice} (Confidence: {department.confidence:.2f})\n"
        f"{format_probabilities(department.probabilities)}"
    )
)
print(format_box(f"Noul (urgent): {urgent.noul:.2f} (P(yes))"))
print(
    format_box(
        f"Score (frustration): {frustration.score:.2f} (Confidence: {frustration.confidence:.2f})\n"
        f"{format_probabilities(frustration.probabilities)} (levels 0-2)"
    )
)
