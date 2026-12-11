from typing import Annotated, List, TypedDict
from langchain_core.documents import Document
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    repo_id: str
    question: str
    rewritten_query: str
    retrieved_docs: List[Document]
    graded_docs: List[Document]
    retry_count: int
    generation: str