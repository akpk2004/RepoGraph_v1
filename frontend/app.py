import json
import time
import uuid
import httpx
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RepoGraph — Codebase Onboarding Agent", layout="wide")


@st.cache_resource
def get_http_client() -> httpx.Client:
    return httpx.Client(base_url=API_URL, timeout=180.0)


client = get_http_client()

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "repo_id" not in st.session_state:
    st.session_state.repo_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# Wait briefly for FastAPI lifespan startup if container just booted, and auto-select pre-indexed demo repo
if st.session_state.repo_id is None:
    for _ in range(15):
        try:
            health = client.get("/health", timeout=2.0).json()
            repos = health.get("indexed_repos", [])
            if repos:
                st.session_state.repo_id = repos[0]
            break
        except Exception:
            time.sleep(1)

st.title("RepoGraph: Self-Correcting Codebase Onboarding Agent")

with st.sidebar:
    st.header("1. Index Repository")
    repo_source = st.text_input(
        "GitHub URL or Local Folder Path",
        placeholder="https://github.com/tiangolo/fastapi",
    )
    if st.button("Index Repository", type="primary", use_container_width=True):
        if repo_source.strip():
            with st.spinner("Cloning, AST-chunking, and embedding locally..."):
                try:
                    res = client.post("/repos/index", json={"source": repo_source.strip()})
                    if res.status_code == 200:
                        data = res.json()
                        st.session_state.repo_id = data["repo_id"]
                        st.session_state.messages = []
                        st.success(
                            f"Indexed `{data['repo_id']}` ({data['files_indexed']} files, {data['chunks_created']} chunks)"
                        )
                    else:
                        st.error(res.json().get("detail", "Indexing failed"))
                except Exception as e:
                    st.error(f"Backend error: {e}")

    if st.session_state.repo_id:
        st.info(f"Active Repo: `{st.session_state.repo_id}`")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Referenced Files"):
                for f in msg["sources"]:
                    st.code(f, language="text")

if prompt := st.chat_input("Ask about architecture, data flow, or specific functions..."):
    if not st.session_state.repo_id:
        st.warning("Please index a repository in the sidebar first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_box = st.status("Running LangGraph pipeline...", expanded=True)
        answer_placeholder = st.empty()
        full_answer = ""
        sources = []
        t0 = time.perf_counter()

        NODE_LABELS = {
            "retrieve": "Searching Hybrid BM25 + Chroma index & reranking locally...",
            "grade": "Batch-grading chunk relevance via Groq...",
            "rewrite": "Low relevance detected — rewriting search query...",
            "synthesize": "Synthesizing architectural explanation...",
        }

        with client.stream(
            "POST",
            "/chat/stream",
            json={
                "repo_id": st.session_state.repo_id,
                "session_id": st.session_state.session_id,
                "question": prompt,
            },
        ) as response:
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                payload = json.loads(line[6:])
                if payload["type"] == "status":
                    status_box.write(NODE_LABELS.get(payload["node"], payload["node"]))
                elif payload["type"] == "sources":
                    sources = payload["files"]
                elif payload["type"] == "token":
                    full_answer += payload["content"]
                    answer_placeholder.markdown(full_answer + "▌")
                elif payload["type"] == "error":
                    status_box.update(label="Pipeline Error", state="error", expanded=True)
                    st.error(f"Backend error: {payload['message']}")
                    break
                elif payload["type"] == "done":
                    elapsed = time.perf_counter() - t0
                    status_box.update(label=f"Complete in {elapsed:.2f}s", state="complete", expanded=False)
                    answer_placeholder.markdown(full_answer)

        if sources:
            with st.expander("Referenced Files"):
                for f in sources:
                    st.code(f, language="text")

        st.session_state.messages.append(
            {"role": "assistant", "content": full_answer, "sources": sources}
        )