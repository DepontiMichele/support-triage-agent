# Support Triage Agent

A small agentic pipeline that turns an unstructured inbound message (support
chat, email, WhatsApp) into a structured, validated, actionable decision.

## Why this exists

This is a generalized version of the pattern I use in production at my
current internship, where incoming messages have to be classified,
structured, and routed automatically. Rather than share client-confidential
code, I rebuilt the same core logic — classify → extract → validate →
decide — as a clean, standalone project.

## The pipeline

```
message ─▶ CLASSIFY ─▶ EXTRACT ─▶ VALIDATE ─▶ DECIDE ─▶ action
                            ▲          │
                            └─ retry ──┘ (if extraction is incomplete)
```

1. **Classify** — the model picks one category out of a fixed set
   (`order_status`, `complaint`, `refund_request`, `general_question`).
2. **Extract** — based on the category, the model pulls out the specific
   fields that matter for that case (e.g. an order ID, a severity level).
3. **Validate** — the extracted fields are checked against an explicit
   schema. If something required is missing, the pipeline **retries the
   extraction** with the same message, up to a configurable limit, instead
   of silently passing bad data downstream.
4. **Decide** — the validated category maps to a concrete next action
   (e.g. route to logistics, escalate to a human, hit the FAQ bot).

## Design decisions worth explaining

- **No agent framework.** This is a custom orchestration loop, not
  LangGraph/CrewAI. For a pipeline this shape (fixed steps, not open-ended
  planning), a framework adds indirection without adding much — I'd reach
  for one on something with genuinely dynamic branching or many tool calls.
- **Validation is not optional.** The part of this that would actually
  break in production isn't the LLM call — it's trusting an LLM's output
  without checking it. The retry loop exists because models don't always
  follow field-extraction instructions on the first try, especially on
  ambiguous input.
- **Mock mode.** The whole pipeline runs and is testable without an API
  key (`--mock`), using canned model responses. This is also how
  `test_triage.py` verifies the retry logic deterministically, without
  depending on real (non-deterministic) model output.

## Running it

```bash
pip install -r requirements.txt

# No API key needed — runs the built-in demo with 3 example messages
python triage_agent.py --mock

# Real run against Claude (needs ANTHROPIC_API_KEY set)
export ANTHROPIC_API_KEY=your-key-here
python triage_agent.py --message "Your message here" --live

# Tests (no API key needed)
python test_triage.py
```

## What I'd add next

- Confidence scores on classification, to route low-confidence cases to a
  human instead of guessing.
- A proper schema library (e.g. Pydantic) instead of a plain field-name
  list, for richer validation (types, formats, not just presence).
- Logging attempts/warnings somewhere durable instead of printing them, for
  observability once this runs unattended.
