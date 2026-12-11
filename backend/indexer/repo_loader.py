import os
import shutil
import stat
import subprocess
from pathlib import Path
from typing import List, Tuple

ALLOWED_EXTENSIONS = {
    ".py": "python",
    ".js": "js",
    ".jsx": "js",
    ".ts": "ts",
    ".tsx": "ts",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".cpp": "cpp",
    ".md": "markdown",
}
IGNORE_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build"}


def _remove_readonly(func, path, _exc_info):
    """Clear Windows read-only flag on .git pack/index files before deletion."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def prepare_repo(source: str, repo_id: str, base_dir: str = "./data/repos") -> Path:
    target_dir = Path(base_dir) / repo_id
    if source.startswith(("http://", "https://")):
        if target_dir.exists():
            shutil.rmtree(target_dir, onexc=_remove_readonly)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", source, str(target_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        return target_dir

    local_path = Path(source).resolve()
    if not local_path.exists():
        raise FileNotFoundError(f"Local path not found: {source}")
    return local_path


def load_source_files(repo_path: Path) -> List[Tuple[str, str, str]]:
    files: List[Tuple[str, str, str]] = []
    for root, dirs, filenames in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
        for fname in filenames:
            ext = Path(fname).suffix.lower()
            if ext in ALLOWED_EXTENSIONS:
                full_path = Path(root) / fname
                try:
                    content = full_path.read_text(encoding="utf-8", errors="ignore")
                    if content.strip():
                        rel_path = str(full_path.relative_to(repo_path))
                        files.append((rel_path, ALLOWED_EXTENSIONS[ext], content))
                except Exception:
                    continue
    return files