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
from backend.indexer.vector_store import get_embeddings, get_reranker, index_repository
from backend.graph.workflow import build_graph


@asynccontextmanager
async def lifespan(app: FastAPI):
    Path("./data").mkdir(parents=True, exist_ok=True)
    get_embeddings()
    get_reranker()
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


@app.post("/repos/index")
def index_repo_endpoint(req: IndexRequest):
    try:
        repo_id = re.sub(r"[^a-zA-Z0-9_-]", "_", req.source.rstrip("/").split("/")[-1])
        repo_path = prepare_repo(req.source, repo_id)
        files = load_source_files(repo_path)
        chunk_count = index_repository(repo_id, files)
        return {"repo_id": repo_id, "files_indexed": len(files), "chunks_created": chunk_count}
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

    return StreamingResponse(event_generator(), media_type="text/event-stream")