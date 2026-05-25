import asyncio
import datetime
from pathlib import Path

import yaml

from py2lightrag.config import REPORTS_DIR
from py2lightrag.query.retriever import AnswerResult, Retriever


def load_questions(yaml_path: Path) -> list[dict]:
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    return data["questions"]


async def run_eval(
    retrievers: list[Retriever],
    questions: list[dict],
    out_dir: Path | None = None,
) -> Path:
    out_dir = out_dir or REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{ts}_results.md"

    results: dict[str, dict[str, AnswerResult]] = {}
    for q in questions:
        results[q["id"]] = {}
        for ret in retrievers:
            print(f"  [{q['id']}] {ret.name} ...", end=" ", flush=True)
            try:
                ar = await ret.answer(q["text"])
            except Exception as e:
                ar = AnswerResult(
                    answer=f"ERROR: {e}",
                    hits=[],
                    latency_sec=0.0,
                    retriever_name=ret.name,
                )
            print(f"{ar.latency_sec:.1f}s")
            results[q["id"]][ret.name] = ar

    _write_markdown(out_path, questions, retrievers, results)
    return out_path


def _write_markdown(
    out_path: Path,
    questions: list[dict],
    retrievers: list[Retriever],
    results: dict[str, dict[str, AnswerResult]],
) -> None:
    ret_names = [r.name for r in retrievers]
    lines: list[str] = [
        "# Py2LightRAG 評価結果\n",
        f"生成日時: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n",
    ]

    header = "| ID | type | 質問 | " + " | ".join(ret_names) + " |"
    sep = "|---|---|---|" + "|".join(["---"] * len(ret_names)) + "|"
    lines.extend([header, sep])

    for q in questions:
        qid = q["id"]
        qtype = q["type"]
        qtext = q["text"][:60].replace("|", "｜") + "..."
        cells = []
        for name in ret_names:
            ar = results[qid].get(name)
            if ar:
                cells.append(f"{ar.latency_sec:.1f}s")
            else:
                cells.append("-")
        lines.append(f"| {qid} | {qtype} | {qtext} | " + " | ".join(cells) + " |")

    lines.append("\n---\n")
    lines.append("## 回答詳細\n")
    for q in questions:
        qid = q["id"]
        lines.append(f"### {qid} — {q['text']}\n")
        for name in ret_names:
            ar = results[qid].get(name)
            if ar is None:
                continue
            lines.append(f"**{name}** ({ar.latency_sec:.1f}s)\n")
            lines.append(f"採点: `[ ]`\n")
            lines.append("```")
            lines.append(ar.answer[:2000])
            lines.append("```\n")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[ok] report saved → {out_path}")
