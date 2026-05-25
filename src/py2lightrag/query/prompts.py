SYSTEM_PROMPT = """\
You are an expert Python developer. Answer the question about the Python source code based on the provided context.
Be specific and reference concrete class names, function names, and file locations.
Answer in Japanese.\
"""

RAG_ANSWER_TMPL = """\
以下のコンテキストを参照して質問に答えてください。

## コンテキスト

{context}

## 質問

{question}
"""


def build_chroma_prompt(question: str, hits: list[dict]) -> str:
    context_parts = []
    for i, hit in enumerate(hits, 1):
        meta = hit.get("metadata", {})
        location = f"{meta.get('file', '?')}:{meta.get('start_line', '?')}-{meta.get('end_line', '?')}"
        context_parts.append(f"[{i}] {location}\n{hit['text']}")
    context = "\n\n".join(context_parts)
    return RAG_ANSWER_TMPL.format(context=context, question=question)
