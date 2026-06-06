"""
Billing FAQ RAG Chatbot
Retrieval-Augmented Generation chatbot for utility billing support.
Uses sentence embeddings for semantic search + an LLM for answer generation.
"""

import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# --- Knowledge Base ---

FAQ_DATA = [
    {
        "question": "How do I pay my utility bill online?",
        "answer": "You can pay your utility bill online by logging into your account portal, selecting 'Make a Payment', and entering your payment details. We accept Visa, Mastercard, and direct bank transfer."
    },
    {
        "question": "Why is my bill higher than usual this month?",
        "answer": "Higher bills are often caused by increased usage during extreme weather, a new appliance, or a leak. You can review your usage history in the portal to identify spikes. If you suspect a meter error, contact support to request an inspection."
    },
    {
        "question": "How can I set up automatic payments?",
        "answer": "To set up automatic payments, go to Account Settings > Payment Methods > AutoPay. Enter your bank account or card details and choose your preferred payment date. You will receive a reminder email 3 days before each payment."
    },
    {
        "question": "What happens if I miss a payment?",
        "answer": "If a payment is missed, a late fee of $5 or 1.5% of the overdue amount (whichever is greater) will be applied. Service may be suspended after 60 days of non-payment. Contact us immediately if you are having trouble paying - we offer payment plans."
    },
    {
        "question": "How do I read my electricity meter?",
        "answer": "Your electricity meter shows usage in kilowatt-hours (kWh). Read the digits from left to right, ignoring any digits in red. Subtract last month's reading from the current reading to calculate your usage for the period."
    },
    {
        "question": "Can I get a bill extension or payment plan?",
        "answer": "Yes. We offer payment plans for customers experiencing financial hardship. Contact our billing support team to discuss options. Plans typically spread the balance over 3-6 months with no additional interest."
    },
    {
        "question": "How do I update my billing address?",
        "answer": "Log in to your account and go to Profile > Contact Information > Edit Address. Changes take effect on your next billing cycle. You can also call customer service to update your address over the phone."
    },
    {
        "question": "What is the Time-of-Use pricing plan?",
        "answer": "Time-of-Use (TOU) pricing charges different rates depending on when you use electricity. Off-peak hours (nights and weekends) have lower rates, while on-peak hours (weekday mornings and evenings) cost more. Shifting usage to off-peak periods can reduce your bill."
    },
    {
        "question": "How do I dispute a charge on my bill?",
        "answer": "To dispute a charge, log in and go to Billing > Dispute a Charge, or call our support line. Disputes must be submitted within 60 days of the bill date. We will investigate and respond within 10 business days."
    },
    {
        "question": "Is there a budget billing option?",
        "answer": "Yes. Budget billing averages your estimated annual usage and divides it into equal monthly payments, so your bill is predictable year-round. Any difference is reconciled at the end of the year. Enroll under Account Settings > Budget Billing."
    },
    {
        "question": "How do I report a power outage?",
        "answer": "Report outages by calling our 24/7 outage hotline or using the outage map on our website. Have your account number or service address ready. You can also sign up for outage alerts via SMS or email in your notification settings."
    },
    {
        "question": "What government rebates or assistance programs are available?",
        "answer": "Low-income customers may qualify for the Ontario Electricity Support Program (OESP), which provides a monthly credit on your bill. Other rebates may be available for energy-efficient appliances. Visit the rebates section of our website or contact support to check eligibility."
    },
]


class BillingChatbot:
    """
    A RAG-based chatbot that retrieves relevant FAQ entries
    and generates a grounded answer using semantic similarity.
    """

    def __init__(self, top_k: int = 3, similarity_threshold: float = 0.3):
        print("Loading embedding model...")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.top_k = top_k
        self.threshold = similarity_threshold
        self.faq = FAQ_DATA
        self._build_index()

    def _build_index(self):
        """Encode all FAQ questions into embedding vectors."""
        questions = [item["question"] for item in self.faq]
        self.embeddings = self.model.encode(questions, convert_to_numpy=True)
        print(f"Index built: {len(self.faq)} FAQ entries loaded.")

    def retrieve(self, query: str) -> list[dict]:
        """Find the top-k most semantically similar FAQ entries."""
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        scores = cosine_similarity(query_embedding, self.embeddings)[0]
        top_indices = np.argsort(scores)[::-1][: self.top_k]

        results = []
        for idx in top_indices:
            if scores[idx] >= self.threshold:
                results.append({
                    "question": self.faq[idx]["question"],
                    "answer": self.faq[idx]["answer"],
                    "score": float(scores[idx]),
                })
        return results

    def generate_response(self, query: str, retrieved: list[dict]) -> str:
        """
        Compose a response from retrieved context.
        In production this would call an LLM (e.g. OpenAI, Anthropic).
        Here we use a template-based approach for demo purposes.
        """
        if not retrieved:
            return (
                "I'm sorry, I couldn't find a specific answer to your question in our knowledge base. "
                "Please contact our support team directly for assistance."
            )

        best = retrieved[0]

        # If the top match is highly confident, return it directly
        if best["score"] >= 0.7:
            return best["answer"]

        # Otherwise, synthesize from multiple sources
        response = f"Based on our billing FAQ, here is what I found:\n\n"
        response += f"{best['answer']}"

        if len(retrieved) > 1 and retrieved[1]["score"] >= self.threshold:
            response += f"\n\nYou may also find this relevant: {retrieved[1]['answer']}"

        return response

    def chat(self, query: str) -> dict:
        """Full RAG pipeline: retrieve then generate."""
        retrieved = self.retrieve(query)
        response = self.generate_response(query, retrieved)
        return {
            "query": query,
            "response": response,
            "sources": [r["question"] for r in retrieved],
            "top_score": retrieved[0]["score"] if retrieved else 0.0,
        }


def main():
    chatbot = BillingChatbot()
    print("\n--- Billing Support Chatbot ---")
    print("Type your question or 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not user_input:
            continue

        result = chatbot.chat(user_input)
        print(f"\nBot: {result['response']}")
        print(f"     [Sources: {', '.join(result['sources'][:2])}]\n")


if __name__ == "__main__":
    main()
