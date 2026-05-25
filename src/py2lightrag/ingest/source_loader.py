import importlib.util
import shutil
from pathlib import Path

from py2lightrag.config import RAW_DIR


def find_stdlib_path(target: str) -> Path:
    spec = importlib.util.find_spec(target)
    if spec is None:
        raise ValueError(f"Module '{target}' not found in stdlib")
    if spec.submodule_search_locations:
        return Path(list(spec.submodule_search_locations)[0])
    if spec.origin is None:
        raise ValueError(f"Module '{target}' has no origin path")
    return Path(spec.origin)


def fetch_target(target: str) -> Path:
    src = find_stdlib_path(target)
    dst = RAW_DIR / target
    dst.mkdir(parents=True, exist_ok=True)

    if src.is_dir():
        for py_file in src.glob("**/*.py"):
            rel = py_file.relative_to(src)
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(py_file, dst / rel)
        count = len(list(dst.glob("**/*.py")))
        print(f"[ok] fetched {target}/ ({count} files) → {dst}")
    else:
        shutil.copy2(src, dst / src.name)
        print(f"[ok] fetched {target} (1 file) → {dst / src.name}")

    return dst


def list_py_files(target: str) -> list[Path]:
    target_dir = RAW_DIR / target
    if not target_dir.exists():
        raise FileNotFoundError(
            f"Target '{target}' not fetched yet. Run: py2lightrag fetch --target {target}"
        )
    return sorted(target_dir.glob("**/*.py"))
