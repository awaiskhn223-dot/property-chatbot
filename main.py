"""
Phase 7 — FastAPI endpoint

Exposes POST /ask with the LangGraph CRAG pipeline.
"""
from fastapi import FastAPI
from pydantic import BaseModel
from graph import build_graph, GraphState

app = FastAPI(title="Property Chatbot API", version="1.0")

# Build graph once on startup
graph_app = build_graph()


class AskRequest(BaseModel):
    question: str
    city: str | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[str]


@app.get("/")
def root():
    return {"status": "ok", "message": "Property Chatbot API"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    initial_state = GraphState(
        query=req.question,
        original_query=req.question,
        city=req.city,
        results=[],
        graded=[],
        answer="",
        sources=[],
        attempts=0,
    )

    final_state = graph_app.invoke(initial_state)

    return AskResponse(
        answer=final_state["answer"],
        sources=final_state["sources"],
    )