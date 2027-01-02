"""
Phase 6 — Streamlit UI

Simple chat interface for the Property Chatbot.
Calls the LangGraph CRAG pipeline from graph.py.
"""
import streamlit as st
from graph import build_graph, GraphState

st.set_page_config(page_title="Property Chatbot", page_icon="🏠", layout="wide")

st.title("🏠 Property Chatbot")
st.caption("Ask about properties in plain English — answers come only from the data")

# Build the graph once
@st.cache_resource
def get_app():
    return build_graph()

app = get_app()

# Simple test
st.write("Streamlit is running ✅")

# Input
query = st.text_input("Ask a question:", placeholder="5 Marla plot in DHA Lahore")

if st.button("Ask") and query:
    with st.spinner("Searching properties..."):
        initial_state = GraphState(
            query=query,
            original_query=query,
            city=None,
            results=[],
            graded=[],
            answer="",
            sources=[],
            attempts=0,
        )
        final_state = app.invoke(initial_state)

    st.subheader("Answer")
    st.write(final_state["answer"])

    st.subheader("Sources")
    st.write(final_state["sources"])