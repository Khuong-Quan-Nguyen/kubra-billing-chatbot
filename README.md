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
Answer Generation  (Claude, grounded in retrieved entries)
     |
     v
Answer + Source Citations
```

**RAG pipeline:**
1. FAQ entries are embedded into dense vectors at startup
2. Each user query is embedded and compared against all FAQ vectors using cosine similarity
3. The top-k most relevant entries are retrieved
4. The retrieved entries are passed to Claude as a grounded system prompt, and the model answers using only that context

### Grounding and fallback

The system prompt instructs the model to answer *only* from the retrieved
entries and to say so when they do not cover the question. Two guards sit
around the model:

- **Nothing retrieved, no model call.** If no entry clears the similarity
  threshold, the bot returns its "contact support" message without calling
  Claude at all - there is nothing to ground an answer in.
- **Template fallback.** If the API is unreachable, rate limited, errors, or
  refuses, generation degrades to the original template response instead of
  failing the request. The bot also runs fully offline this way when no API
  credentials are configured.

## Features

- Semantic search - finds relevant answers even when the user does not use exact keywords
- Grounded answer generation with Claude, with an offline template fallback
- Web chat UI showing confidence and sources for every answer
- REST API via FastAPI with `/chat`, `/faq`, and `/health` endpoints
- Confidence scoring on every response
- Source citations so users can verify answers
- Full test suite with pytest, including the LLM path (stubbed - no API calls)

## Project Structure

```
kubra-billing-chatbot/
- src/
  - chatbot.py       # Core RAG pipeline
  - api.py           # FastAPI REST API + web UI
  - static/          # Chat front end (HTML/CSS/JS)
- tests/
  - test_chatbot.py  # Unit tests
- requirements.txt
- README.md
```

## Getting Started

```bash
# Install dependencies
pip install -r requirements.txt

# Configure credentials (optional - without it the bot uses template responses)
export ANTHROPIC_API_KEY=sk-ant-...

# Run the CLI chatbot
python src/chatbot.py

# Run the API server, then open http://localhost:8000 for the chat UI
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

## Configuration

`BillingChatbot` takes four options:

| Option | Default | Purpose |
| --- | --- | --- |
| `top_k` | `3` | How many FAQ entries to retrieve |
| `similarity_threshold` | `0.3` | Minimum cosine similarity to count as a match |
| `use_llm` | `True` | Set `False` to force template generation (used by the tests) |
| `llm_model` | `claude-opus-5` | Model used for answer generation |

Credentials are resolved by the Anthropic SDK, so `ANTHROPIC_API_KEY`,
`ANTHROPIC_AUTH_TOKEN`, and an `ant auth login` profile all work. With none of
them set, the bot starts in template mode and says so at startup.

## Tech Stack

- **Python 3.11**
- **sentence-transformers** - semantic embeddings
- **scikit-learn** - cosine similarity
- **anthropic** - grounded answer generation (Claude Opus 5)
- **FastAPI** - REST API and static UI hosting
- **pytest** - testing

## Skills Demonstrated

- Retrieval-Augmented Generation (RAG) architecture
- NLP and semantic search
- REST API design and deployment
- Python software engineering best practices
- Unit testing
