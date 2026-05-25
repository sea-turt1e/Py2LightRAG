from pathlib import Path

from py2lightrag.config import CHUNK_MAX_TOKENS, RAW_DIR

_CHARS_PER_TOKEN = 4


def _split_raw(text: str, max_chars: int, rel_path: str) -> list[dict]:
    lines = text.splitlines(keepends=True)
    chunks: list[dict] = []
    current: list[str] = []
    current_chars = 0
    start_line = 1

    for i, line in enumerate(lines, 1):
        current.append(line)
        current_chars += len(line)
        if current_chars >= max_chars:
            end_line = i
            body = "".join(current)
            header = f"# File: {rel_path} (lines {start_line}-{end_line})\n"
            chunks.append(
                {
                    "text": header + body,
                    "file": rel_path,
                    "start_line": start_line,
                    "end_line": end_line,
                    "mode": "A",
                    "kind": "raw",
                }
            )
            current = []
            current_chars = 0
            start_line = i + 1

    if current:
        end_line = start_line + len(current) - 1
        body = "".join(current)
        header = f"# File: {rel_path} (lines {start_line}-{end_line})\n"
        chunks.append(
            {
                "text": header + body,
                "file": rel_path,
                "start_line": start_line,
                "end_line": end_line,
                "mode": "A",
                "kind": "raw",
            }
        )

    return chunks


def chunk_mode_a(file_path: Path, target: str) -> list[dict]:
    text = file_path.read_text(encoding="utf-8", errors="replace")
    rel_path = str(file_path.relative_to(RAW_DIR / target))
    max_chars = CHUNK_MAX_TOKENS * _CHARS_PER_TOKEN
    return _split_raw(text, max_chars, rel_path)


def chunk_mode_c(file_path: Path, target: str) -> list[dict]:
    from py2lightrag.ingest.ast_extractor import extract_module_info, module_info_to_summary

    rel_path = str(file_path.relative_to(RAW_DIR / target))
    max_chars = CHUNK_MAX_TOKENS * _CHARS_PER_TOKEN

    raw_chunks = _split_raw(
        file_path.read_text(encoding="utf-8", errors="replace"),
        max_chars,
        rel_path,
    )
    for c in raw_chunks:
        c["mode"] = "C"

    info = extract_module_info(file_path)
    ast_chunks = module_info_to_summary(info, rel_path)

    return raw_chunks + ast_chunks


def chunk_files(py_files: list[Path], target: str, mode: str) -> list[dict]:
    if mode not in ("A", "C"):
        raise ValueError(f"Unknown mode: {mode!r}. Choose A or C.")
    all_chunks: list[dict] = []
    for f in py_files:
        if mode == "A":
            all_chunks.extend(chunk_mode_a(f, target))
        else:
            all_chunks.extend(chunk_mode_c(f, target))
    return all_chunks
