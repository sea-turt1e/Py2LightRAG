import asyncio
from pathlib import Path

import chromadb
import numpy as np
import ollama as ollama_client

from py2lightrag.config import (
    CHROMA_DIR,
    EMBED_MODEL,
    OLLAMA_HOST,
)


def _get_collection(target: str) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR / target))
    return client.get_or_create_collection(
        name=target,
        metadata={"hnsw:space": "cosine"},
    )


async def _embed_texts(texts: list[str]) -> list[list[float]]:
    client = ollama_client.AsyncClient(host=OLLAMA_HOST)
    sem = asyncio.Semaphore(4)

    async def _one(text: str) -> list[float]:
        async with sem:
            resp = await client.embed(model=EMBED_MODEL, input=text)
            return resp.embeddings[0]

    return await asyncio.gather(*[_one(t) for t in texts])


async def ainsert_chunks(chunks: list[dict], target: str) -> None:
    collection = _get_collection(target)

    ids = [f"{c['file']}:{c['start_line']}-{c['end_line']}:{c['kind']}" for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {"file": c["file"], "start_line": c["start_line"], "end_line": c["end_line"], "kind": c["kind"]}
        for c in chunks
    ]

    batch_size = 32
    for i in range(0, len(chunks), batch_size):
        batch_ids = ids[i : i + batch_size]
        batch_docs = documents[i : i + batch_size]
        batch_meta = metadatas[i : i + batch_size]
        batch_embeddings = await _embed_texts(batch_docs)
        collection.add(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_meta,
            embeddings=batch_embeddings,
        )
        print(f"  chroma: inserted {min(i + batch_size, len(chunks))}/{len(chunks)} chunks")

    print(f"[ok] Chroma ingest done → {CHROMA_DIR / target}")


async def aquery(question: str, target: str, k: int = 8) -> list[dict]:
    collection = _get_collection(target)
    embeddings = await _embed_texts([question])
    results = collection.query(query_embeddings=embeddings, n_results=k)
    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({"text": doc, "metadata": meta, "score": 1.0 - dist})
    return hits


def insert_chunks(chunks: list[dict], target: str) -> None:
    asyncio.run(ainsert_chunks(chunks, target))


def query(question: str, target: str, k: int = 8) -> list[dict]:
    return asyncio.run(aquery(question, target, k))
