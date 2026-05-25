import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent

OLLAMA_HOST: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL: str = os.environ.get("LLM_MODEL", "qwen2.5-coder:7b")
EMBED_MODEL: str = os.environ.get("EMBED_MODEL", "bge-m3:latest")
EMBED_DIM: int = int(os.environ.get("EMBED_DIM", "1024"))
NUM_CTX: int = int(os.environ.get("NUM_CTX", "4096"))
# HTTP タイムアウト: Ollama が 2 分間無応答ならハングと判断して中断
LLM_TIMEOUT: int = int(os.environ.get("LLM_TIMEOUT", "120"))

# LightRAG に渡す前のチャンクサイズ上限（トークン数の目安）
CHUNK_MAX_TOKENS: int = int(os.environ.get("CHUNK_MAX_TOKENS", "800"))

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
LIGHTRAG_DIR: Path = DATA_DIR / "lightrag"
CHROMA_DIR: Path = DATA_DIR / "chroma"
AST_CHUNKS_DIR: Path = DATA_DIR / "ast_chunks"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
