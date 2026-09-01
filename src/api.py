"""
REST API for the Billing FAQ Chatbot.
Run with: uvicorn api:app --reload
"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from chatbot import BillingChatbot

app = FastAPI(
    title="Billing FAQ Chatbot API",
    description="RAG-based chatbot for utility billing customer support.",
    version="1.0.0",
)

# Serve the web UI
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Load chatbot once at startup
chatbot = BillingChatbot()


@app.get("/", include_in_schema=False)
def index():
    """Serve the chat front end."""
    return FileResponse(STATIC_DIR / "index.html")


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    query: str
    response: str
    sources: list[str]
    confidence: float


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "faq_count": len(chatbot.faq),
        "generator": chatbot.llm_model if chatbot.client else "template",
    }


@app.post("/chat", response_model=QueryResponse)
def ask(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    result = chatbot.chat(request.question)
    return QueryResponse(
        query=result["query"],
        response=result["response"],
        sources=result["sources"],
        confidence=round(result["top_score"], 3),
    )


@app.get("/faq")
def list_faq():
    """Return all available FAQ topics."""
    return {"topics": [item["question"] for item in chatbot.faq]}
