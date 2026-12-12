from functools import lru_cache
import pickle
from pathlib import Path
from typing import Dict, List, Tuple
from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder

LANG_MAP = {
    "python": Language.PYTHON,
    "js": Language.JS,
    "ts": Language.TS,
    "go": Language.GO,
    "rust": Language.RUST,
    "java": Language.JAVA,
    "cpp": Language.CPP,
    "markdown": Language.MARKDOWN,
}

_embeddings = None
_reranker = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
        )
    return _embeddings


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
    return _reranker


def index_repository(repo_id: str, files: List[Tuple[str, str, str]], base_dir: str = "./data/indexes") -> int:
    docs: List[Document] = []
    for rel_path, lang_key, content in files:
        splitter = RecursiveCharacterTextSplitter.from_language(
            language=LANG_MAP[lang_key],
            chunk_size=1200,
            chunk_overlap=150,
        )
        chunks = splitter.create_documents(
            texts=[content],
            metadatas=[{"source": rel_path, "language": lang_key}],
        )
        docs.extend(chunks)

    if not docs:
        raise ValueError("No supported source code files found in repository.")

    index_dir = Path(base_dir) / repo_id
    index_dir.mkdir(parents=True, exist_ok=True)

    Chroma.from_documents(
        documents=docs,
        embedding=get_embeddings(),
        persist_directory=str(index_dir / "chroma"),
        collection_name=repo_id,
    )

    bm25 = BM25Retriever.from_documents(docs, k=10)
    with open(index_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)

    # Clear cache if this repo_id was re-indexed
    load_hybrid_retriever.cache_clear()
    return len(docs)


class HybridRetriever:
    """In-memory Reciprocal Rank Fusion (RRF) combining BM25 + ChromaDB."""

    def __init__(self, bm25_retriever: BM25Retriever, dense_retriever, weights: Tuple[float, float] = (0.4, 0.6)):
        self.bm25 = bm25_retriever
        self.dense = dense_retriever
        self.weights = weights

    def _fuse(self, bm25_docs: List[Document], dense_docs: List[Document], c: int = 60) -> List[Document]:
        scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}

        for rank, doc in enumerate(bm25_docs):
            key = f"{doc.metadata.get('source', '')}::{doc.page_content}"
            scores[key] = scores.get(key, 0.0) + self.weights[0] / (rank + c)
            doc_map[key] = doc

        for rank, doc in enumerate(dense_docs):
            key = f"{doc.metadata.get('source', '')}::{doc.page_content}"
            scores[key] = scores.get(key, 0.0) + self.weights[1] / (rank + c)
            doc_map[key] = doc

        ranked_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
        return [doc_map[k] for k in ranked_keys]

    def invoke(self, query: str) -> List[Document]:
        return self._fuse(self.bm25.invoke(query), self.dense.invoke(query))


@lru_cache(maxsize=8)
def load_hybrid_retriever(repo_id: str, base_dir: str = "./data/indexes") -> HybridRetriever:
    index_dir = Path(base_dir) / repo_id
    vectorstore = Chroma(
        persist_directory=str(index_dir / "chroma"),
        embedding_function=get_embeddings(),
        collection_name=repo_id,
    )
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

    with open(index_dir / "bm25.pkl", "rb") as f:
        bm25_retriever = pickle.load(f)

    return HybridRetriever(bm25_retriever=bm25_retriever, dense_retriever=dense_retriever)