# Billing FAQ RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot for utility billing customer support, built with Python. Designed to reduce support ticket volume by answering common billing questions instantly using semantic search over a structured knowledge base.

## How It Works

```
User Question
     |
     v
Sentence Embedding  (all-MiniLM-L6-v2)
     |
     v
Cosine Similarity Search  over FAQ knowledge base
     |
     v
Top-K Retrieval  (most relevant FAQ entries)
     |
     v
Response Generation  (template or LLM-augmented)
     |
     v
Answer + Source Citations
```

**RAG pipeline:**
1. FAQ entries are embedded into dense vectors at startup
2. Each user query is embedded and compared against all FAQ vectors using cosine similarity
3. The top-k most relevant entries are retrieved
4. A response is generated from the retrieved context (extendable to OpenAI/Anthropic for production)

## Features

- Semantic search - finds relevant answers even when the user does not use exact keywords
- REST API via FastAPI with `/chat`, `/faq`, and `/health` endpoints
- Confidence scoring on every response
- Source citations so users can verify answers
- Easily extendable knowledge base (JSON-based FAQ)
- Full test suite with pytest

## Project Structure

```
kubra-billing-chatbot/
- src/
  - chatbot.py       # Core RAG pipeline
  - api.py           # FastAPI REST API
- tests/
  - test_chatbot.py  # Unit tests
- requirements.txt
- README.md
```

## Getting Started

```bash
# Install dependencies
pip install -r requirements.txt

# Run the CLI chatbot
python src/chatbot.py

# Run the API server
cd src && uvicorn api:app --reload

# Run tests
pytest tests/ -v
```

## API Usage

```bash
# Ask a question
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I set up automatic payments?"}'

# Response
{
  "query": "How do I set up automatic payments?",
  "response": "To set up automatic payments, go to Account Settings > Payment Methods > AutoPay...",
  "sources": ["How can I set up automatic payments?"],
  "confidence": 0.872
}
```

## Extending to Production

To connect a real LLM (e.g. Anthropic Claude or OpenAI GPT-4), replace the `generate_response` method in `chatbot.py` with an API call, passing the retrieved FAQ context as the system prompt. This keeps responses grounded and avoids hallucination.

## Tech Stack

- **Python 3.11**
- **sentence-transformers** - semantic embeddings
- **scikit-learn** - cosine similarity
- **FastAPI** - REST API
- **pytest** - testing

## Skills Demonstrated

- Retrieval-Augmented Generation (RAG) architecture
- NLP and semantic search
- REST API design and deployment
- Python software engineering best practices
- Unit testing
