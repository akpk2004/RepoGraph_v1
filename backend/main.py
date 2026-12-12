import asyncio
import json
import re
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=True)

from backend.indexer.repo_loader import load_source_files, prepare_repo
from backend.indexer.vector_store import get_embeddings, get_reranker, index_repository, load_hybrid_retriever
from backend.graph.workflow import build_graph


def _sync_index_pipeline(source: str, repo_id: str) -> dict:
    repo_path = prepare_repo(source, repo_id)
    files = load_source_files(repo_path)
    chunk_count = index_repository(repo_id, files)
    load_hybrid_retriever(repo_id)  # Warm LRU cache immediately
    return {"repo_id": repo_id, "files_indexed": len(files), "chunks_created": chunk_count}


@asynccontextmanager
async def lifespan(app: FastAPI):
    Path("./data/indexes").mkdir(parents=True, exist_ok=True)
    # 1. Warm PyTorch models into RAM
    get_embeddings()
    get_reranker()

    # 2. Pre-index RepoGraph's own codebase so visitors have an instant live demo
    if not (Path("./data/indexes/repograph_demo")).exists() and Path("./backend").exists():
        await asyncio.to_thread(_sync_index_pipeline, ".", "repograph_demo")
    else:
        for existing in Path("./data/indexes").iterdir():
            if existing.is_dir():
                load_hybrid_retriever(existing.name)

    async with AsyncSqliteSaver.from_conn_string("./data/checkpoints.sqlite") as checkpointer:
        app.state.graph = build_graph(checkpointer)
        yield


app = FastAPI(title="RepoGraph — Self-Correcting Codebase Onboarding Agent", lifespan=lifespan)


class IndexRequest(BaseModel):
    source: str


class ChatRequest(BaseModel):
    repo_id: str
    session_id: str
    question: str


@app.get("/health")
def health_check():
    indexed = [p.name for p in Path("./data/indexes").iterdir() if p.is_dir()] if Path("./data/indexes").exists() else []
    return {"status": "ok", "indexed_repos": indexed}


@app.post("/repos/index")
async def index_repo_endpoint(req: IndexRequest):
    try:
        repo_id = re.sub(r"[^a-zA-Z0-9_-]", "_", req.source.rstrip("/").split("/")[-1]) or "local_repo"
        return await asyncio.to_thread(_sync_index_pipeline, req.source, repo_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    async def event_generator():
        try:
            inputs = {
                "repo_id": req.repo_id,
                "question": req.question,
                "rewritten_query": "",
                "retry_count": 0,
            }
            config = {"configurable": {"thread_id": req.session_id}}

            async for event in app.state.graph.astream_events(inputs, config=config, version="v2"):
                kind = event["event"]
                node = event.get("metadata", {}).get("langgraph_node", "")

                if kind == "on_chain_start" and node in {"retrieve", "grade", "rewrite", "synthesize"}:
                    yield f"data: {json.dumps({'type': 'status', 'node': node})}\n\n"

                elif kind == "on_chain_end" and node == "grade":
                    output = event.get("data", {}).get("output", {})
                    if isinstance(output, dict):
                        docs = output.get("graded_docs", [])
                        files = sorted({d.metadata["source"] for d in docs})
                        yield f"data: {json.dumps({'type': 'sources', 'files': files})}\n\n"

                elif kind == "on_chat_model_stream" and node == "synthesize":
                    chunk = event["data"]["chunk"].content
                    if chunk:
                        yield f"data: {json.dumps({'type': 'token', 'content': chunk})}\n\n"

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as e:
            traceback.print_exc()
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # Disables reverse-proxy buffering
    )