import asyncio
import os
from typing import List
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from backend.graph.state import AgentState
from backend.indexer.vector_store import get_reranker, load_hybrid_retriever


class BatchGradeOutput(BaseModel):
    reasoning: str = Field(description="Brief 1-sentence analysis of relevant chunks.")
    relevant_indices: List[int] = Field(description="0-based indices of relevant chunks.")


_fast_llm = None
_smart_llm = None


def _get_fast_llm() -> ChatGroq:
    global _fast_llm
    if _fast_llm is None:
        _fast_llm = ChatGroq(
            model=os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b"),
            temperature=0,
            max_tokens=256,  # Grading JSON is tiny; capping max_tokens speeds up scheduling
        )
    return _fast_llm


def _get_smart_llm() -> ChatGroq:
    global _smart_llm
    if _smart_llm is None:
        _smart_llm = ChatGroq(
            model=os.getenv("GROQ_SMART_MODEL", "openai/gpt-oss-120b"),
            temperature=0.1,
            streaming=True,  # Guarantees immediate token streaming via astream_events
        )
    return _smart_llm


def _sync_retrieve_and_rerank(repo_id: str, query: str):
    retriever = load_hybrid_retriever(repo_id)
    reranker = get_reranker()
    raw_docs = retriever.invoke(query)[:10]  # Cap at 10 candidates for fast CPU reranking
    if not raw_docs:
        return []

    pairs = [[query, doc.page_content] for doc in raw_docs]
    scores = reranker.predict(pairs, batch_size=10)
    ranked = sorted(zip(scores, raw_docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in ranked[:4]]


async def retrieve_node(state: AgentState):
    query = state.get("rewritten_query") or state["question"]
    # Run CPU-bound Chroma + MiniLM reranking off the main asyncio event loop
    top_docs = await asyncio.to_thread(_sync_retrieve_and_rerank, state["repo_id"], query)
    return {"retrieved_docs": top_docs}


async def grade_node(state: AgentState):
    docs = state["retrieved_docs"]
    if not docs:
        return {"graded_docs": []}

    formatted = "\n\n".join(
        f"[{i}] File: {d.metadata['source']}\n{d.page_content[:900]}" for i, d in enumerate(docs)
    )
    grader = _get_fast_llm().with_structured_output(BatchGradeOutput)
    res = await grader.ainvoke(
        f"Question: {state['question']}\n\nChunks:\n{formatted}\n\n"
        "Select the indices of code chunks relevant to answering the question."
    )
    valid = [docs[i] for i in res.relevant_indices if 0 <= i < len(docs)]
    return {"graded_docs": valid}


async def rewrite_node(state: AgentState):
    res = await _get_fast_llm().ainvoke(
        f"Rewrite this codebase question into concise function, class, or module keywords: '{state['question']}'. "
        "Return ONLY the rewritten query."
    )
    return {"rewritten_query": res.content.strip(), "retry_count": state.get("retry_count", 0) + 1}


async def synthesize_node(state: AgentState):
    docs = state["graded_docs"] or state["retrieved_docs"][:3]
    context = "\n\n---\n\n".join(
        f"File: `{d.metadata['source']}`\n```\n{d.page_content}\n```" for d in docs
    )
    # Static system prompt stays first to maximize Groq automatic KV-cache prefix hits
    res = await _get_smart_llm().ainvoke([
        (
            "system",
            "You are a Staff Software Engineer onboarding a developer to this repository. "
            "Explain clearly using ONLY the provided code context, cite exact file paths in backticks, "
            "and trace how modules interact end-to-end.",
        ),
        ("user", f"Context:\n{context}\n\nQuestion: {state['question']}"),
    ])
    return {"generation": res.content}


def route_after_grade(state: AgentState) -> str:
    if len(state["graded_docs"]) >= 2 or state.get("retry_count", 0) >= 1:
        return "synthesize"
    return "rewrite"


def build_graph(checkpointer):
    builder = StateGraph(AgentState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade", grade_node)
    builder.add_node("rewrite", rewrite_node)
    builder.add_node("synthesize", synthesize_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade",
        route_after_grade,
        {"synthesize": "synthesize", "rewrite": "rewrite"},
    )
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("synthesize", END)
    return builder.compile(checkpointer=checkpointer)