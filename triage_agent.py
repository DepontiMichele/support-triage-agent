"""
Support Triage Agent
=====================

A small agentic pipeline that takes an unstructured inbound message
(e.g. a customer support request received via chat, email, or WhatsApp)
and turns it into a structured, actionable decision.

Pipeline (custom orchestration, no framework):

    1. CLASSIFY  -> what kind of request is this?
    2. EXTRACT   -> pull the structured fields relevant to that category
    3. VALIDATE  -> check the model's output against an expected schema;
                    retry with a corrective prompt if it's malformed
    4. DECIDE    -> map the structured result to a concrete next action

This mirrors the shape of real production automation work: an LLM is
useful, but the parts that make it trustworthy are the plumbing around
it -- explicit schemas, validation, and a retry path for when the model
doesn't follow instructions on the first try.

Usage:
    python triage_agent.py --mock                  # no API key needed, uses example messages
    python triage_agent.py --message "..." --live   # calls Claude, needs ANTHROPIC_API_KEY
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Optional


# ---------------------------------------------------------------------------
# 1. Domain model: what a "triaged message" looks like once we're done
# ---------------------------------------------------------------------------

CATEGORIES = ["order_status", "complaint", "refund_request", "general_question"]

# Each category has its own expected extraction schema. This is the
# contract the model has to satisfy -- if it doesn't, we retry.
SCHEMAS: dict[str, list[str]] = {
    "order_status": ["order_id", "customer_name"],
    "complaint": ["issue_summary", "severity"],
    "refund_request": ["order_id", "reason"],
    "general_question": ["topic"],
}

ACTIONS: dict[str, str] = {
    "order_status": "route_to_logistics_lookup",
    "complaint": "escalate_to_human_if_severity_high",
    "refund_request": "route_to_refund_workflow",
    "general_question": "route_to_faq_bot",
}


@dataclass
class TriageResult:
    category: str
    fields: dict[str, Any]
    action: str
    attempts: int = 1
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 2. LLM client wrapper -- swappable between "live" (Claude API) and "mock"
#    (canned responses), so the pipeline logic can be demoed and tested
#    without needing an API key.
# ---------------------------------------------------------------------------

class LLMClient:
    """Thin wrapper so the orchestration logic doesn't care whether it's
    talking to a real model or a mock."""

    def __init__(self, mock: bool = False):
        self.mock = mock
        if not mock:
            import anthropic
            self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

    def complete_json(self, system: str, user: str, mock_response: Optional[dict] = None) -> dict:
        """Ask the model for a JSON object matching a prompt. Returns a
        parsed dict, or raises ValueError if the response isn't valid JSON."""
        if self.mock:
            return mock_response or {}

        resp = self.client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=500,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        raw = resp.content[0].text.strip()
        # Models sometimes wrap JSON in markdown fences despite instructions.
        if raw.startswith("```"):
            raw = raw.strip("`").removeprefix("json").strip()
        return json.loads(raw)


# ---------------------------------------------------------------------------
# 3. The pipeline itself
# ---------------------------------------------------------------------------

def classify(llm: LLMClient, message: str, mock_response: Optional[dict] = None) -> str:
    system = (
        "You classify inbound customer messages into exactly one category: "
        f"{', '.join(CATEGORIES)}. Respond with JSON only: {{\"category\": \"...\"}}."
    )
    result = llm.complete_json(system, message, mock_response)
    category = result.get("category")
    if category not in CATEGORIES:
        raise ValueError(f"Model returned an unknown category: {category!r}")
    return category


def extract_fields(
    llm: LLMClient, message: str, category: str, mock_response: Optional[dict] = None
) -> dict[str, Any]:
    required = SCHEMAS[category]
    system = (
        f"Extract the following fields from the message as JSON: {required}. "
        "If a field isn't present in the message, use null. JSON only, no prose."
    )
    return llm.complete_json(system, message, mock_response)


def validate_fields(category: str, fields: dict[str, Any]) -> list[str]:
    """Returns a list of missing/invalid field names. Empty list = valid."""
    required = SCHEMAS[category]
    return [f for f in required if fields.get(f) in (None, "", [])]


def decide_action(category: str) -> str:
    return ACTIONS[category]


def triage(
    llm: LLMClient,
    message: str,
    max_retries: int = 2,
    mock_classify: Optional[dict] = None,
    mock_extract: Optional[dict] = None,
) -> TriageResult:
    warnings: list[str] = []

    category = classify(llm, message, mock_classify)

    attempts = 0
    fields: dict[str, Any] = {}
    while attempts <= max_retries:
        attempts += 1
        fields = extract_fields(llm, message, category, mock_extract)
        missing = validate_fields(category, fields)
        if not missing:
            break
        warnings.append(f"Attempt {attempts}: missing/invalid fields {missing}")
        if attempts > max_retries:
            warnings.append("Max retries reached — proceeding with incomplete data.")

    action = decide_action(category)

    return TriageResult(
        category=category,
        fields=fields,
        action=action,
        attempts=attempts,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 4. CLI / demo entry point
# ---------------------------------------------------------------------------

MOCK_EXAMPLES = [
    {
        "message": "Hi, I ordered a chair three weeks ago (order #A19283) and it still hasn't arrived. My name is Laura Bianchi.",
        "mock_classify": {"category": "order_status"},
        "mock_extract": {"order_id": "A19283", "customer_name": "Laura Bianchi"},
    },
    {
        "message": "This is the second time my delivery arrives damaged. I'm really frustrated at this point.",
        "mock_classify": {"category": "complaint"},
        "mock_extract": {"issue_summary": "repeated damaged deliveries", "severity": "high"},
    },
    {
        "message": "What are your opening hours on weekends?",
        "mock_classify": {"category": "general_question"},
        "mock_extract": {"topic": "opening hours"},
    },
]


def run_mock_demo() -> None:
    print("Running triage agent in MOCK mode (no API key needed)\n" + "=" * 60)
    llm = LLMClient(mock=True)
    for i, example in enumerate(MOCK_EXAMPLES, start=1):
        result = triage(
            llm,
            example["message"],
            mock_classify=example["mock_classify"],
            mock_extract=example["mock_extract"],
        )
        print(f"\n--- Message {i} ---")
        print(f"Input:    {example['message']}")
        print(f"Category: {result.category}")
        print(f"Fields:   {result.fields}")
        print(f"Action:   {result.action}")
        if result.warnings:
            print(f"Warnings: {result.warnings}")


def run_live(message: str) -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY not set. Export it or use --mock instead.", file=sys.stderr)
        sys.exit(1)
    llm = LLMClient(mock=False)
    result = triage(llm, message)
    print(json.dumps(result.__dict__, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Support triage agent (classify -> extract -> validate -> decide)")
    parser.add_argument("--message", type=str, help="A message to triage using the live API")
    parser.add_argument("--live", action="store_true", help="Call the real Claude API instead of using mock data")
    parser.add_argument("--mock", action="store_true", help="Run the built-in mock demo (default if no flags given)")
    args = parser.parse_args()

    if args.live and args.message:
        run_live(args.message)
    else:
        run_mock_demo()


if __name__ == "__main__":
    main()
