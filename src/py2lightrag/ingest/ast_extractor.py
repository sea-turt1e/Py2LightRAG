from dataclasses import dataclass, field
from pathlib import Path

import libcst as cst
from libcst.metadata import MetadataWrapper, PositionProvider


@dataclass
class FuncInfo:
    name: str
    params: list[str]
    decorators: list[str]
    start_line: int
    end_line: int
    is_async: bool


@dataclass
class ClassInfo:
    name: str
    bases: list[str]
    methods: list[FuncInfo]
    start_line: int
    end_line: int


@dataclass
class ModuleInfo:
    file: str
    classes: list[ClassInfo] = field(default_factory=list)
    functions: list[FuncInfo] = field(default_factory=list)


def _decorator_name(d: cst.Decorator) -> str:
    dec = d.decorator
    if isinstance(dec, cst.Name):
        return f"@{dec.value}"
    if isinstance(dec, cst.Attribute):
        parts: list[str] = []
        node: cst.BaseExpression = dec
        while isinstance(node, cst.Attribute):
            parts.append(node.attr.value)
            node = node.value
        if isinstance(node, cst.Name):
            parts.append(node.value)
        return "@" + ".".join(reversed(parts))
    if isinstance(dec, cst.Call):
        func = dec.func
        if isinstance(func, cst.Name):
            return f"@{func.value}(...)"
        if isinstance(func, cst.Attribute):
            return f"@{func.attr.value}(...)"
    return "@..."


def _bases_of(node: cst.ClassDef) -> list[str]:
    bases: list[str] = []
    for arg in node.bases:
        val = arg.value
        if isinstance(val, cst.Name):
            bases.append(val.value)
        elif isinstance(val, cst.Attribute):
            bases.append(f"{val.value.value}.{val.attr.value}")  # type: ignore[union-attr]
    return bases


class _Collector(cst.CSTVisitor):
    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(self) -> None:
        self.classes: list[ClassInfo] = []
        self.functions: list[FuncInfo] = []
        self._class_stack: list[list[FuncInfo]] = []

    def _get_lines(self, node: cst.CSTNode) -> tuple[int, int]:
        pos = self.get_metadata(PositionProvider, node)
        return pos.start.line, pos.end.line

    def _make_func_info(self, node: cst.FunctionDef) -> FuncInfo:
        start, end = self._get_lines(node)
        params = [
            p.name.value
            for p in node.params.params
            if isinstance(p.name, cst.Name)
        ]
        decorators = [_decorator_name(d) for d in node.decorators]
        return FuncInfo(
            name=node.name.value,
            params=params,
            decorators=decorators,
            start_line=start,
            end_line=end,
            is_async=node.asynchronous is not None,
        )

    def visit_ClassDef(self, node: cst.ClassDef) -> None:
        self._class_stack.append([])

    def leave_ClassDef(self, node: cst.ClassDef) -> None:
        methods = self._class_stack.pop()
        start, end = self._get_lines(node)
        self.classes.append(
            ClassInfo(
                name=node.name.value,
                bases=_bases_of(node),
                methods=methods,
                start_line=start,
                end_line=end,
            )
        )

    def visit_FunctionDef(self, node: cst.FunctionDef) -> None:
        info = self._make_func_info(node)
        if self._class_stack:
            self._class_stack[-1].append(info)
        else:
            self.functions.append(info)


def extract_module_info(file_path: Path) -> ModuleInfo:
    source = file_path.read_text(encoding="utf-8", errors="replace")
    try:
        module = cst.parse_module(source)
        wrapper = MetadataWrapper(module)
        collector = _Collector()
        wrapper.visit(collector)
        return ModuleInfo(
            file=str(file_path),
            classes=collector.classes,
            functions=collector.functions,
        )
    except cst.ParserSyntaxError:
        return ModuleInfo(file=str(file_path))


def module_info_to_summary(info: ModuleInfo, rel_path: str) -> list[dict]:
    """ModuleInfo をテキストチャンクに変換して LightRAG 挿入用に返す。"""
    chunks: list[dict] = []

    for cls in info.classes:
        method_lines: list[str] = []
        for m in cls.methods:
            prefix = "async def" if m.is_async else "def"
            dec_str = "  " + "\n  ".join(m.decorators) + "\n" if m.decorators else ""
            method_lines.append(f"{dec_str}  {prefix} {m.name}({', '.join(m.params)}): ...")

        bases_str = f"({', '.join(cls.bases)})" if cls.bases else ""
        body = (
            f"class {cls.name}{bases_str}:\n"
            + ("\n".join(method_lines) if method_lines else "    pass")
        )
        header = f"# File: {rel_path} (lines {cls.start_line}-{cls.end_line}) [AST summary]\n"
        chunks.append(
            {
                "text": header + body,
                "file": rel_path,
                "start_line": cls.start_line,
                "end_line": cls.end_line,
                "mode": "C",
                "kind": "ast",
            }
        )

    if info.functions:
        lines: list[str] = []
        for fn in info.functions:
            prefix = "async def" if fn.is_async else "def"
            lines.append(f"{prefix} {fn.name}({', '.join(fn.params)}): ...")
        header = f"# File: {rel_path} [top-level functions — AST summary]\n"
        chunks.append(
            {
                "text": header + "\n".join(lines),
                "file": rel_path,
                "start_line": info.functions[0].start_line,
                "end_line": info.functions[-1].end_line,
                "mode": "C",
                "kind": "ast",
            }
        )

    return chunks
