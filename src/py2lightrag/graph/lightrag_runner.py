import asyncio
from pathlib import Path

import numpy as np
import ollama as ollama_client
from lightrag import LightRAG, QueryParam
from lightrag.llm.ollama import ollama_model_complete
from lightrag.utils import EmbeddingFunc

from py2lightrag.config import (
    EMBED_DIM,
    EMBED_MODEL,
    LIGHTRAG_DIR,
    LLM_MODEL,
    LLM_TIMEOUT,
    NUM_CTX,
    OLLAMA_HOST,
)


def _working_dir(target: str, mode: str) -> Path:
    d = LIGHTRAG_DIR / f"{target}_{mode.lower()}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _build_rag(working_dir: Path) -> LightRAG:
    async def _embed(texts: list[str]) -> np.ndarray:
        client = ollama_client.AsyncClient(host=OLLAMA_HOST)
        resp = await client.embed(model=EMBED_MODEL, input=texts)
        return np.array(resp.embeddings, dtype=np.float32)

    embedding_func = EmbeddingFunc(
        embedding_dim=EMBED_DIM,
        max_token_size=8192,
        func=_embed,
    )

    return LightRAG(
        working_dir=str(working_dir),
        llm_model_func=ollama_model_complete,
        llm_model_name=LLM_MODEL,
        llm_model_kwargs={
            "host": OLLAMA_HOST,
            "options": {"num_ctx": NUM_CTX},
            # Ollama が 2 分間無応答ならハングと判断（正常時は数秒〜数十秒で完了）
            "timeout": LLM_TIMEOUT,
        },
        embedding_func=embedding_func,
        # LightRAG ワーカー側タイムアウト: HTTP タイムアウトの 10 倍（リトライ込みの猶予）
        default_llm_timeout=LLM_TIMEOUT * 10,
        # ローカル 7B: 1 並列が最も安定
        llm_model_max_async=1,
    )


async def ainsert_chunks(chunks: list[dict], target: str, mode: str) -> None:
    """チャンクを LightRAG に 1 件ずつ投入する。"""
    wd = _working_dir(target, mode)
    rag = _build_rag(wd)

    await rag.initialize_storages()

    total = len(chunks)
    failed = 0
    for i, chunk in enumerate(chunks, 1):
        try:
            await rag.ainsert(chunk["text"], file_paths=chunk["file"])
            print(f"  {i}/{total}  {chunk['file']} [{chunk['start_line']}-{chunk['end_line']}]")
        except Exception as e:
            failed += 1
            print(f"  {i}/{total}  [FAILED] {chunk['file']}: {type(e).__name__}")

    await rag.finalize_storages()
    ok = total - failed
    print(f"[ok] LightRAG ingest done → {wd}  ({ok}/{total} chunks succeeded)")
    if failed:
        print(f"  [!] {failed} chunk(s) failed — データを削除して再実行するか、そのまま続行できます")


async def aquery(
    question: str,
    target: str,
    mode: str,
    retrieval_mode: str = "hybrid",
) -> str:
    wd = _working_dir(target, mode)
    rag = _build_rag(wd)
    await rag.initialize_storages()
    result = await rag.aquery(question, param=QueryParam(mode=retrieval_mode))
    await rag.finalize_storages()
    return result


def insert_chunks(chunks: list[dict], target: str, mode: str) -> None:
    asyncio.run(ainsert_chunks(chunks, target, mode))


def query(
    question: str,
    target: str,
    mode: str,
    retrieval_mode: str = "hybrid",
) -> str:
    return asyncio.run(aquery(question, target, mode, retrieval_mode))
