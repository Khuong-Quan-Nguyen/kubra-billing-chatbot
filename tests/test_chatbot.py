"""
Tests for the Billing FAQ Chatbot.
Run with: pytest tests/test_chatbot.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

import pytest
from chatbot import BillingChatbot


@pytest.fixture(scope="module")
def chatbot():
    # Retrieval tests assert on template wording, so keep generation
    # deterministic and offline even when API credentials are present.
    return BillingChatbot(use_llm=False)


def test_retrieval_returns_results(chatbot):
    results = chatbot.retrieve("How do I pay my bill?")
    assert len(results) > 0


def test_retrieval_scores_are_valid(chatbot):
    results = chatbot.retrieve("late payment fee")
    for r in results:
        assert 0.0 <= r["score"] <= 1.0


def test_payment_query(chatbot):
    result = chatbot.chat("How can I pay online?")
    assert "payment" in result["response"].lower() or "pay" in result["response"].lower()
    assert result["top_score"] > 0.3


def test_autopay_query(chatbot):
    result = chatbot.chat("Can I set up automatic payments?")
    assert "autopay" in result["response"].lower() or "automatic" in result["response"].lower()


def test_unknown_query_returns_fallback(chatbot):
    result = chatbot.chat("What is the weather like today?")
    assert "support" in result["response"].lower() or result["top_score"] < 0.3


def test_dispute_query(chatbot):
    result = chatbot.chat("I want to dispute a charge on my bill")
    assert result["top_score"] > 0.3
    assert len(result["sources"]) > 0


def test_response_is_string(chatbot):
    result = chatbot.chat("What is budget billing?")
    assert isinstance(result["response"], str)
    assert len(result["response"]) > 10


# --- LLM generation -------------------------------------------------------
# These stub the Anthropic client so the generation path is covered without
# network access, credentials, or per-run API cost.

import anthropic


class _Block:
    def __init__(self, text):
        self.type = "text"
        self.text = text


class _Response:
    def __init__(self, text="", stop_reason="end_turn"):
        self.content = [_Block(text)] if text else []
        self.stop_reason = stop_reason


class _StubMessages:
    """Records the request and returns a canned response or raises."""

    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


class _StubClient:
    def __init__(self, response=None, error=None):
        self.messages = _StubMessages(response, error)


def _with_stub(chatbot, stub):
    """Temporarily swap in a stub client (the fixture is module-scoped)."""
    chatbot.client = stub
    return stub


def test_llm_answer_is_used_when_client_present(chatbot):
    stub = _with_stub(chatbot, _StubClient(_Response("Log in and choose AutoPay.")))
    try:
        result = chatbot.chat("How do I set up automatic payments?")
        assert result["response"] == "Log in and choose AutoPay."
    finally:
        chatbot.client = None


def test_llm_prompt_is_grounded_in_retrieved_entries(chatbot):
    stub = _with_stub(chatbot, _StubClient(_Response("ok")))
    try:
        chatbot.chat("How do I set up automatic payments?")
        call = stub.messages.calls[0]
        # The retrieved answers must reach the model as the system prompt...
        assert "AutoPay" in call["system"]
        assert "ONLY the FAQ entries" in call["system"]
        # ...and the user's question must be the user turn, not the prompt.
        assert call["messages"][0]["content"] == "How do I set up automatic payments?"
    finally:
        chatbot.client = None


def test_api_failure_falls_back_to_template(chatbot):
    error = anthropic.APIConnectionError(request=None)
    _with_stub(chatbot, _StubClient(error=error))
    try:
        result = chatbot.chat("How can I pay online?")
        # Template wording, produced without the model.
        assert "portal" in result["response"].lower()
    finally:
        chatbot.client = None


def test_refusal_falls_back_to_template(chatbot):
    _with_stub(chatbot, _StubClient(_Response("blocked", stop_reason="refusal")))
    try:
        result = chatbot.chat("How can I pay online?")
        assert result["response"] != "blocked"
        assert "portal" in result["response"].lower()
    finally:
        chatbot.client = None


def test_empty_llm_response_falls_back_to_template(chatbot):
    _with_stub(chatbot, _StubClient(_Response("")))
    try:
        result = chatbot.chat("How can I pay online?")
        assert len(result["response"]) > 10
    finally:
        chatbot.client = None


def test_no_retrieval_skips_the_llm(chatbot):
    """An ungrounded question must never reach the model."""
    stub = _with_stub(chatbot, _StubClient(_Response("should not be called")))
    try:
        result = chatbot.chat("What is the weather like today?")
        assert stub.messages.calls == []
        assert "support" in result["response"].lower()
    finally:
        chatbot.client = None
