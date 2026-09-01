"""
Billing FAQ RAG Chatbot
Retrieval-Augmented Generation chatbot for utility billing support.
Uses sentence embeddings for semantic search + Claude for answer generation.

Generation runs through the Anthropic API when credentials are available and
falls back to a deterministic template otherwise, so the bot still works
offline and in CI.
"""

import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import anthropic
except ImportError:  # the template fallback does not need the SDK
    anthropic = None


DEFAULT_MODEL = "claude-opus-5"

# The retrieved FAQ entries are the model's only permitted source of truth.
# Everything that keeps the answer grounded lives here.
SYSTEM_PROMPT = """You are a billing support assistant for a utility company.

Answer the customer's question using ONLY the FAQ entries below. They were retrieved by semantic search and are your only source of truth.

Rules:
- Never invent policy details, fees, deadlines, phone numbers, or URLs that do not appear in the entries.
- If the entries do not actually answer the question, say so plainly and point the customer to the support team. Do not guess.
- Prefer the customer's own wording for their situation, and keep the answer under 120 words.
- Write as the support assistant. Never mention "FAQ entries", "context", "retrieval", or that you were given documents.

FAQ entries:
{context}"""

NO_MATCH_MESSAGE = (
    "I'm sorry, I couldn't find a specific answer to your question in our knowledge base. "
    "Please contact our support team directly for assistance."
)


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

    def __init__(
        self,
        top_k: int = 3,
        similarity_threshold: float = 0.3,
        use_llm: bool = True,
        llm_model: str = DEFAULT_MODEL,
    ):
        print("Loading embedding model...")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.top_k = top_k
        self.threshold = similarity_threshold
        self.faq = FAQ_DATA
        self.llm_model = llm_model
        self.client = self._init_llm() if use_llm else None
        self._build_index()

    def _init_llm(self):
        """
        Build an Anthropic client, or return None to run in template mode.

        Credentials resolve from ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, or an
        `ant auth login` profile, so we let the SDK do the lookup instead of
        checking an env var ourselves.
        """
        if anthropic is None:
            print("anthropic SDK not installed - using template responses.")
            return None

        try:
            client = anthropic.Anthropic()
            # The client constructs happily without credentials and only fails
            # at request time, so probe once here. This keeps /health honest and
            # avoids a doomed round trip on every message. Any failure at all -
            # missing key, bad model, no network - means template mode.
            client.with_options(timeout=10.0, max_retries=0).models.retrieve(
                self.llm_model
            )
        except Exception as exc:
            print(
                f"LLM unavailable ({type(exc).__name__}) - using template responses."
            )
            return None

        print(f"LLM generation enabled: {self.llm_model}")
        return client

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
        Generate an answer grounded in the retrieved FAQ entries.

        Claude writes the answer when credentials are available; any API failure
        degrades to the template so the bot keeps answering instead of erroring.
        """
        # Nothing cleared the similarity threshold, so there is nothing to
        # ground an answer in. Refuse rather than let the model improvise.
        if not retrieved:
            return NO_MATCH_MESSAGE

        if self.client is not None:
            try:
                return self._llm_response(query, retrieved)
            except anthropic.RateLimitError:
                print("[warn] Rate limited - falling back to template response.")
            except anthropic.APIConnectionError:
                print("[warn] API unreachable - falling back to template response.")
            except anthropic.APIStatusError as exc:
                print(f"[warn] API error {exc.status_code} - falling back to template.")
            except (RuntimeError, ValueError) as exc:
                print(f"[warn] Unusable LLM response ({exc}) - falling back to template.")

        return self._template_response(retrieved)

    def _llm_response(self, query: str, retrieved: list[dict]) -> str:
        """Ask Claude to answer using only the retrieved entries."""
        context = "\n\n".join(
            f"Q: {item['question']}\nA: {item['answer']}" for item in retrieved
        )

        response = self.client.messages.create(
            model=self.llm_model,
            max_tokens=1024,
            system=SYSTEM_PROMPT.format(context=context),
            # Grounded rewriting of short text - low effort keeps the chat
            # responsive without costing answer quality.
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": query}],
        )

        if response.stop_reason == "refusal":
            raise RuntimeError("model declined to answer")

        text = "".join(
            block.text for block in response.content if block.type == "text"
        ).strip()
        if not text:
            raise RuntimeError("no text in response")
        return text

    def _template_response(self, retrieved: list[dict]) -> str:
        """
        Deterministic fallback used offline, in tests, and on API failure.
        Stitches the retrieved answers together without a model.
        """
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
