import os
import json
from typing import TypedDict

from dotenv import load_dotenv
from groq import Groq
from langgraph.graph import StateGraph, END

from search import (
    load_chroma_collection,
    load_bm25_index,
    load_properties,
    load_embedding_model,
    hybrid_search_with_city_filter,
)

# -----------------------------
# Setup
# -----------------------------

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

collection = load_chroma_collection()
bm25_result = load_bm25_index()
bm25 = bm25_result["bm25"]
props = load_properties()
texts = props["texts"]
ids = props["ids"]
metadatas = props["metadatas"]
model = load_embedding_model()


# -----------------------------
# State
# -----------------------------

class GraphState(TypedDict):
    query: str
    original_query: str
    city: str | None
    results: list
    graded: list
    answer: str
    sources: list[str]
    attempts: int


# -----------------------------
# Nodes
# -----------------------------

def retrieve_node(state):
    query = state["query"]
    city = state["city"]

    results = hybrid_search_with_city_filter(
        collection, model, bm25, ids, metadatas,
        query, city=city, top_k=5,
    )

    state["results"] = results
    return state


def grade_node(state):
    results = state["results"]
    query = state["query"]

    if not results:
        state["graded"] = []
        return state

    context = ""
    for i, (property_id, score) in enumerate(results, 1):
        index = ids.index(property_id)
        metadata = metadatas[index]
        text = texts[index]

        context += f"[{i}] ID: {property_id}\n"
        context += f"City: {metadata['city']} | Type: {metadata['property_type']} | "
        context += f"Size: {metadata['size']} | Price: {metadata['price']:,} PKR\n"
        context += f"Description: {text}\n\n"

    prompt = (
        "You are grading retrieval quality.\n"
        "For EACH property below, decide if it is RELEVANT to the user's question.\n"
        "Return ONLY a JSON array — no explanation, no markdown.\n"
        "Format: [{\"id\": \"P001\", \"relevant\": true}, ...]\n\n"
        f"Question: {query}\n\n"
        f"Properties:\n{context}"
    )

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "You grade retrieval relevance. Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
    )

    raw = response.choices[0].message.content.strip()

    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.replace("json", "", 1).strip()

    verdicts = json.loads(raw)
    relevant_ids = {v["id"] for v in verdicts if v.get("relevant") is True}

    graded = [(pid, score) for pid, score in results if pid in relevant_ids]
    state["graded"] = graded
    return state


def rewrite_node(state):
    if "original_query" not in state:
        state["original_query"] = state["query"]

    original_query = state["original_query"]
    attempts = state.get("attempts", 0)

    if attempts == 0:
        prompt = (
            "Rewrite this property search query.\n"
            "Use different wording or synonyms.\n"
            "Keep city, area, size, type, and price the same.\n"
            "Reply with ONLY the rewritten query.\n\n"
            f"Original question: {original_query}"
        )
    else:
        prompt = (
            "Rewrite this property search query to be broader.\n"
            "Rules:\n"
            "- Keep property IDs (like P003, P010) — NEVER remove them.\n"
            "- Keep city names.\n"
            "- Remove area names and exact sizes only.\n"
            "- Do NOT use placeholders like [city] or [property type].\n"
            "Reply with ONLY the rewritten query.\n\n"
            f"Original question: {original_query}"
        )

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "You rewrite search queries."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
    )

    new_query = response.choices[0].message.content.strip()

    if not new_query:
        new_query = original_query

    print(f"Rewrite {attempts + 1}: {original_query} -> {new_query}")

    state["query"] = new_query
    state["attempts"] = attempts + 1
    return state




def generate_node(state):
    graded = state["graded"]
    original_query = state["original_query"]

    context = ""
    sources = []

    for property_id, score in graded:
        index = ids.index(property_id)
        metadata = metadatas[index]
        text = texts[index]

        sources.append(property_id)

        context += f"[Source: {property_id}]\n"
        context += f"City: {metadata['city']} | Type: {metadata['property_type']} | "
        context += f"Size: {metadata['size']} | Price: {metadata['price']:,} PKR\n"
        context += f"Description: {text}\n\n"

    prompt = (
        "Answer the user's question using ONLY the properties below. "
        "Do not use outside knowledge.\n\n"
        "Rules:\n"
        "1. Cite sources as [Source: <property_id>] after each claim.\n"
        "2. If the properties do NOT contain the answer, reply exactly:\n"
        "   I do not know.\n"
        "3. Do not invent information.\n\n"
        f"Question: {original_query}\n\n"
        f"Properties:\n{context}"
    )

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "You are a helpful property assistant. Answer only from the provided properties."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )

    answer = response.choices[0].message.content.strip()

    if not answer:
        answer = "I do not know."

    if "i do not know" in answer.lower():
        sources = []

    state["answer"] = answer
    state["sources"] = sources
    return state



def refuse_node(state):
    state["answer"] = "I do not know."
    state["sources"] = []
    return state


# -----------------------------
# Router
# -----------------------------

def route_after_grade(state):
    if len(state["graded"]) >= 1:
        return "generate"
    if state["attempts"] >= 2:
        return "refuse"
    return "rewrite"


# -----------------------------
# Graph builder
# -----------------------------

def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("generate", generate_node)
    graph.add_node("refuse", refuse_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade")

    graph.add_conditional_edges(
        "grade",
        route_after_grade,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "refuse": "refuse",
        },
    )

    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", END)
    graph.add_edge("refuse", END)

    return graph.compile()



from graph import build_graph, GraphState
app = build_graph()
print("Graph ready")