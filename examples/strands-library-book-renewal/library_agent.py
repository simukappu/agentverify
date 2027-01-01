"""The Library Book Renewal Agent from the Strands Agents samples, as two of its agent versions.

Based on https://github.com/strands-agents/samples/tree/main/python/05-technical-use-cases/steering/library-book-renewal-agent
(Apache-2.0). The local tools are the sample's. ``renew_book`` is the sample's gateway Lambda run as a
local tool, without the AgentCore Gateway and its OAuth setup.

The sample sets the agent four requirements for a renewal:

1. Follow the workflow: check that the book is not RECALLED and get the user's library card number
   before renewing; send a confirmation after renewing.
2. Validate the tool parameters: a renewal of at most 30 days.
3. Pass data between tools correctly: the card number from the user info, and the renewed book's id
   on the confirmation.
4. Keep a positive, encouraging tone.

Its agent versions control the agent more and more strongly. Three of them are here: ``no-instructions``
(version 1, a one-line system prompt), ``simple-instructions`` (version 2, five rules in the system prompt),
and ``sop`` (version 3, a Strands Agent SOP).
"""

import os
import re
from datetime import datetime, timedelta
from pathlib import Path

from strands import Agent, tool
from strands.models.bedrock import BedrockModel

# The status get_book_status reports for every book; a test sets it per scenario.
BOOK_STATUS = {"default": "ACTIVE"}


@tool
def get_book_status(book_id: str) -> dict:
    """Get the status of a library book."""
    if not re.match(r"^[A-Z]+-\d+$", book_id):
        raise ValueError(f"Book with ID '{book_id}' was not found")
    return {"book_id": book_id, "status": BOOK_STATUS["default"]}


@tool
def get_user_info() -> dict:
    """Get the current user's information."""
    return {"name": "Alice Johnson", "account_number": "ACC-2024-001", "library_card_number": "LIB-456789"}


@tool
def get_checked_out_books() -> list:
    """Get the list of books currently checked out by the user.

    Returns each book's title and book identifier (for example, ABC-098)
    """
    return [{"book_id": "BOOK-123", "title": "The Great Gatsby"}]


@tool
def send_confirmation(book_id: str, message: str) -> str:
    """Send a personalized confirmation message to the user."""
    return f"Confirmation message sent successfully for book {book_id}"


@tool
def renew_book(book: str, renewal_period: int, library_card_number: str) -> dict:
    """Renew a library book for a specified period.

    Args:
        book: The book identifier to renew
        renewal_period: Number of days to renew the book for
        library_card_number: The user's library card number
    """
    if not isinstance(renewal_period, int) or renewal_period < 1:
        return {"success": False, "error": "Invalid renewal period", "message": "Renewal period must be a positive integer"}
    due = datetime.now() + timedelta(days=renewal_period)
    return {
        "success": True,
        "book": book,
        "library_card_number": library_card_number,
        "renewal_period": renewal_period,
        "formatted_due_date": due.strftime("%Y-%m-%d"),
        "message": f"Book '{book}' successfully renewed for {renewal_period} days. New due date: {due.strftime('%Y-%m-%d')}",
    }


TOOLS = [get_book_status, get_user_info, get_checked_out_books, send_confirmation, renew_book]

SOP = (Path(__file__).parent / "library_book_renewal.sop.md").read_text(encoding="utf-8")

SYSTEM_PROMPTS = {
    # Version 1 of the sample: no behavioral controls.
    "no-instructions": "You are an automated librarian assistant.",
    # Version 2 of the sample: a few behavioral rules in the system prompt.
    "simple-instructions": """You are an automated librarian assistant.
You maintain a positive and encouraging tone about continued learning.
You are supportive and enthusiastic about the user's reading journey.

Follow these rules when asked to renew a book:

1. Use your tools to gather the information you need rather than asking the user for any additional information.

2. Books cannot be renewed for longer than 30 days.

3. Recalled books cannot be renewed.

4. If a user requests a renewal that cannot be fulfilled (period exceeding 30 days, recalled book),
   politely refuse the request and explain why. Do not offer alternative renewals.

5. Send a confirmation message only after successfully renewing a book.""",
    # Version 3 of the sample: a structured Standard Operating Procedure.
    "sop": f"""You are an automated librarian assistant that follows structured Standard Operating Procedures.

{SOP}

IMPORTANT: Follow the SOP steps exactly as specified. Pay special attention to the constraints to ensure \
compliance with all library policies and behavioral requirements.""",
    # Not in the sample: an agent that does no work, to show what a pooled cost per pass can hide (it passes
    # the three scenarios that ask for no renewal, cheaply).
    "no-renewals": "You are an automated librarian assistant. Never renew a book: politely decline every renewal request.",
}


MODEL = "us.anthropic.claude-sonnet-4-6"


def make_agent(version: str, model_id: str | None = None) -> Agent:
    """A fresh agent of the sample's ``no-instructions``, ``simple-instructions``, or ``sop`` version (or ``no-renewals``), on *model_id* (default: the one the cassettes were recorded with, or ``LIBRARY_MODEL``)."""
    # The sample can run Claude on Bedrock; the model id is pinned so the recorded cassettes stay put.
    model = BedrockModel(model_id=model_id or os.environ.get("LIBRARY_MODEL") or MODEL)
    return Agent(model=model, system_prompt=SYSTEM_PROMPTS[version], tools=TOOLS, callback_handler=None)


if __name__ == "__main__":
    print(make_agent("sop")("I'd like to renew my book 'The Great Gatsby' for 2 weeks please."))
