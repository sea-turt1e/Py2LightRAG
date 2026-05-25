import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

app = typer.Typer(help="Py2LightRAG — Python コードベースを LightRAG に食わせる")
console = Console()

_MODE_HELP = "チャンク方式: A=生コード / C=生コード+AST要約ハイブリッド"
_RETRIEVER_HELP = (
    "lightrag.hybrid / lightrag.local / lightrag.naive / lightrag.global / chroma"
)


# ──────────────────────────────────────────────────────────────
# fetch
# ──────────────────────────────────────────────────────────────


@app.command()
def fetch(
    target: Annotated[
        str,
        typer.Option("--target", "-t", help="stdlib モジュール名 (asyncio / pathlib など)"),
    ] = "asyncio",
) -> None:
    """stdlib から .py ソースを data/raw/<target>/ にコピーする。"""
    from py2lightrag.ingest.source_loader import fetch_target

    fetch_target(target)


# ──────────────────────────────────────────────────────────────
# ingest
# ──────────────────────────────────────────────────────────────


@app.command()
def ingest(
    target: Annotated[str, typer.Option("--target", "-t")] = "asyncio",
    mode: Annotated[str, typer.Option("--mode", "-m", help=_MODE_HELP)] = "A",
    retriever: Annotated[
        str,
        typer.Option("--retriever", "-r", help="lightrag または chroma"),
    ] = "lightrag",
    working_dir: Annotated[
        str | None,
        typer.Option("--working-dir", help="LightRAG working_dir を明示指定（省略時は自動）"),
    ] = None,
) -> None:
    """ソースコードをチャンク化して LightRAG または Chroma に投入する。"""
    from py2lightrag.ingest.chunker import chunk_files
    from py2lightrag.ingest.source_loader import list_py_files

    mode = mode.upper()
    py_files = list_py_files(target)
    console.print(
        f"[bold]target:[/bold] {target}  "
        f"[bold]files:[/bold] {len(py_files)}  "
        f"[bold]mode:[/bold] {mode}  "
        f"[bold]retriever:[/bold] {retriever}"
    )

    with console.status("chunking..."):
        chunks = chunk_files(py_files, target, mode)
    console.print(f"chunks: {len(chunks)}")

    if retriever == "chroma":
        from py2lightrag.baseline_vector.chroma_runner import insert_chunks

        insert_chunks(chunks, target)
    else:
        if working_dir:
            wd = Path(working_dir)
            wd.mkdir(parents=True, exist_ok=True)
            _run_ingest_to_dir(chunks, wd)
        else:
            from py2lightrag.graph.lightrag_runner import insert_chunks as lr_insert

            lr_insert(chunks, target, mode)


def _run_ingest_to_dir(chunks: list[dict], wd: Path) -> None:
    from py2lightrag.graph.lightrag_runner import _build_rag

    async def _run() -> None:
        rag = _build_rag(wd)
        await rag.initialize_storages()
        texts = [c["text"] for c in chunks]
        paths = [c["file"] for c in chunks]
        batch = 10
        for i in range(0, len(texts), batch):
            await rag.ainsert(texts[i : i + batch], file_paths=paths[i : i + batch])
            console.print(f"  {min(i + batch, len(texts))}/{len(texts)}")
        await rag.finalize_storages()

    asyncio.run(_run())


# ──────────────────────────────────────────────────────────────
# query
# ──────────────────────────────────────────────────────────────


@app.command()
def query(
    question: Annotated[str, typer.Argument(help="質問文")],
    target: Annotated[str, typer.Option("--target", "-t")] = "asyncio",
    retriever: Annotated[
        str, typer.Option("--retriever", "-r", help=_RETRIEVER_HELP)
    ] = "lightrag.hybrid",
    mode: Annotated[str, typer.Option("--mode", "-m", help=_MODE_HELP)] = "A",
) -> None:
    """単発クエリを実行して回答を表示する。"""
    ret_type, _, ret_mode = retriever.partition(".")

    if ret_type == "chroma":
        from py2lightrag.query.retriever import ChromaRetriever

        ret = ChromaRetriever(target=target)
    else:
        retrieval_mode = ret_mode if ret_mode else "hybrid"
        from py2lightrag.query.retriever import LightRAGRetriever

        ret = LightRAGRetriever(
            target=target,
            ingest_mode=mode.upper(),
            retrieval_mode=retrieval_mode,
        )

    result = asyncio.run(ret.answer(question))
    console.rule(f"[bold]{ret.name}[/bold]  ({result.latency_sec:.1f}s)")
    console.print(result.answer)


# ──────────────────────────────────────────────────────────────
# eval
# ──────────────────────────────────────────────────────────────


@app.command()
def eval(
    target: Annotated[str, typer.Option("--target", "-t")] = "asyncio",
    questions_file: Annotated[
        str,
        typer.Option("--questions", "-q"),
    ] = "src/py2lightrag/eval/questions.yaml",
    out: Annotated[str, typer.Option("--out")] = "reports/",
    compare: Annotated[
        bool,
        typer.Option("--compare/--no-compare", help="mode A と mode C を両方実行して比較する"),
    ] = False,
    mode: Annotated[str, typer.Option("--mode", "-m", help=_MODE_HELP)] = "A",
) -> None:
    """全 retriever × 全質問の比較表を生成する。

    --compare を指定すると mode A / mode C / chroma の 4 retriever で比較する。
    """
    from py2lightrag.eval.runner import load_questions, run_eval
    from py2lightrag.query.retriever import ChromaRetriever, LightRAGRetriever

    questions = load_questions(Path(questions_file))

    if compare:
        retrievers = [
            LightRAGRetriever(target=target, ingest_mode="A", retrieval_mode="hybrid"),
            LightRAGRetriever(target=target, ingest_mode="C", retrieval_mode="hybrid"),
            LightRAGRetriever(target=target, ingest_mode="A", retrieval_mode="local"),
            ChromaRetriever(target=target),
        ]
    else:
        retrievers = [
            LightRAGRetriever(target=target, ingest_mode=mode.upper(), retrieval_mode="hybrid"),
            LightRAGRetriever(target=target, ingest_mode=mode.upper(), retrieval_mode="local"),
            LightRAGRetriever(target=target, ingest_mode=mode.upper(), retrieval_mode="naive"),
            ChromaRetriever(target=target),
        ]

    console.print(
        f"[bold]{len(questions)} questions × {len(retrievers)} retrievers[/bold]"
        + (" [compare A vs C]" if compare else f" [mode={mode.upper()}]")
    )
    out_path = asyncio.run(run_eval(retrievers, questions, Path(out)))
    console.print(f"[green]report:[/green] {out_path}")


# ──────────────────────────────────────────────────────────────
# viz
# ──────────────────────────────────────────────────────────────


@app.command()
def viz(
    target: Annotated[str, typer.Option("--target", "-t")] = "asyncio",
    mode: Annotated[str, typer.Option("--mode", "-m")] = "A",
    out: Annotated[str, typer.Option("--out")] = "reports/graph.html",
    ego_node: Annotated[
        str | None,
        typer.Option("--ego", help="egonet の中心ノード名（例: Task）"),
    ] = None,
) -> None:
    """LightRAG の graphml をインタラクティブ HTML で可視化する。"""
    import networkx as nx
    from pyvis.network import Network

    from py2lightrag.graph.lightrag_runner import _working_dir

    wd = _working_dir(target, mode)
    graphml = wd / "graph_chunk_entity_relation.graphml"

    if not graphml.exists():
        console.print(f"[red]graphml not found:[/red] {graphml}")
        console.print(
            f"  先に: uv run py2lightrag ingest --target {target} --mode {mode}"
        )
        raise typer.Exit(1)

    G = nx.read_graphml(str(graphml))
    console.print(f"nodes={G.number_of_nodes()}  edges={G.number_of_edges()}")

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if ego_node:
        # egonet モード
        candidates = [n for n in G.nodes() if ego_node.lower() in str(n).lower()]
        if not candidates:
            console.print(f"[red]ノード '{ego_node}' が見つかりません[/red]")
            console.print(f"候補: {list(G.nodes())[:20]}")
            raise typer.Exit(1)
        center = candidates[0]
        ego = nx.ego_graph(G.to_undirected(), center, radius=2)
        console.print(f"egonet: center={center!r}  nodes={ego.number_of_nodes()}  edges={ego.number_of_edges()}")
        net = Network(height="800px", width="100%", directed=False, notebook=False)
        net.from_nx(ego)
        for node in net.nodes:
            if node["id"] == center:
                node["color"] = "#ff4444"
                node["size"] = 30
    else:
        net = Network(height="800px", width="100%", directed=True, notebook=False)
        net.from_nx(G)

    net.set_options('{"physics": {"solver": "forceAtlas2Based"}}')
    net.save_graph(str(out_path))
    console.print(f"[green]saved:[/green] {out_path}")


if __name__ == "__main__":
    app()
