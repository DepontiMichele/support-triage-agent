"""
Minimal tests for the parts of the pipeline that don't need a live API call:
validation logic and the retry loop.
"""

from triage_agent import LLMClient, triage, validate_fields


def test_validate_fields_detects_missing():
    missing = validate_fields("order_status", {"order_id": "A1", "customer_name": None})
    assert missing == ["customer_name"]


def test_validate_fields_passes_when_complete():
    missing = validate_fields("order_status", {"order_id": "A1", "customer_name": "Laura"})
    assert missing == []


def test_triage_retries_on_incomplete_extraction():
    """First extraction attempt is missing a field; the retry succeeds.
    The pipeline should retry automatically and report attempts=2."""

    llm = LLMClient(mock=True)

    call_count = {"n": 0}
    responses = [
        {"order_id": "A1", "customer_name": None},   # attempt 1: incomplete
        {"order_id": "A1", "customer_name": "Laura"},  # attempt 2: complete
    ]

    # Monkey-patch complete_json to simulate a flaky first extraction.
    original = llm.complete_json

    def flaky_complete_json(system, user, mock_response=None):
        if "Extract" in system:
            resp = responses[call_count["n"]]
            call_count["n"] += 1
            return resp
        return mock_response

    llm.complete_json = flaky_complete_json

    result = triage(
        llm,
        "order status message",
        mock_classify={"category": "order_status"},
    )

    assert result.attempts == 2
    assert result.fields["customer_name"] == "Laura"
    assert result.warnings  # should have logged the first failed attempt


if __name__ == "__main__":
    test_validate_fields_detects_missing()
    test_validate_fields_passes_when_complete()
    test_triage_retries_on_incomplete_extraction()
    print("All tests passed.")
