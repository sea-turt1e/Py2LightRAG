import asyncio
import time
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import ollama as ollama_client

from py2lightrag.config import LLM_MODEL, LLM_TIMEOUT, OLLAMA_HOST
from py2lightrag.query.prompts import SYSTEM_PROMPT, build_chroma_prompt


@dataclass
class Hit:
    text: str
    metadata: dict
    score: float


@dataclass
class AnswerResult:
    answer: str
    hits: list[Hit]
    latency_sec: float
    retriever_name: str


async def _llm_answer(prompt: str) -> str:
    client = ollama_client.AsyncClient(host=OLLAMA_HOST)
    resp = await client.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        options={"num_ctx": 8192},
    )
    return resp.message.content


@runtime_checkable
class Retriever(Protocol):
    name: str

    async def retrieve(self, q: str, k: int = 8) -> list[Hit]: ...

    async def answer(self, q: str) -> AnswerResult: ...


class LightRAGRetriever:
    def __init__(self, target: str, ingest_mode: str = "A", retrieval_mode: str = "hybrid") -> None:
        self.target = target
        self.ingest_mode = ingest_mode
        self.retrieval_mode = retrieval_mode
        self.name = f"lightrag.{retrieval_mode}[mode={ingest_mode}]"

    async def retrieve(self, q: str, k: int = 8) -> list[Hit]:
        from py2lightrag.graph.lightrag_runner import aquery
        text = await aquery(q, self.target, self.ingest_mode, self.retrieval_mode)
        return [Hit(text=text, metadata={}, score=1.0)]

    async def answer(self, q: str) -> AnswerResult:
        t0 = time.perf_counter()
        hits = await self.retrieve(q)
        latency = time.perf_counter() - t0
        return AnswerResult(
            answer=hits[0].text if hits else "",
            hits=hits,
            latency_sec=latency,
            retriever_name=self.name,
        )


class ChromaRetriever:
    def __init__(self, target: str, k: int = 8) -> None:
        self.target = target
        self.k = k
        self.name = f"chroma[k={k}]"

    async def retrieve(self, q: str, k: int = 8) -> list[Hit]:
        from py2lightrag.baseline_vector.chroma_runner import aquery
        raw = await aquery(q, self.target, k or self.k)
        return [Hit(text=r["text"], metadata=r["metadata"], score=r["score"]) for r in raw]

    async def answer(self, q: str) -> AnswerResult:
        t0 = time.perf_counter()
        hits = await self.retrieve(q, self.k)
        prompt = build_chroma_prompt(q, [{"text": h.text, "metadata": h.metadata} for h in hits])
        ans = await _llm_answer(prompt)
        latency = time.perf_counter() - t0
        return AnswerResult(
            answer=ans,
            hits=hits,
            latency_sec=latency,
            retriever_name=self.name,
        )
