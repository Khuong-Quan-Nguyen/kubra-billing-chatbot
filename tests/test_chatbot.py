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
    return BillingChatbot()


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
