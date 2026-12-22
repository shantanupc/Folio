"""Application identity and local inference settings."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

APP_NAME = "Folio"
ICON = "📄"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "gemma4:latest"
# Keep the structured response token budget available for the answer.
# Set to None for an Ollama model that does not support thinking controls.
OLLAMA_THINK: bool | None = False
OLLAMA_URL = "http://localhost:11434"
CHUNK_SIZE = 500
OVERLAP = 100
TOP_K = 3
CONTEXT_CHUNKS = 20
CONTEXT_TOKENS = 8192
HISTORY_PATH = Path(__file__).resolve().parent / ".folio" / "history.sqlite3"
VECTOR_DIM = 384
BATCH_SIZE = 16
OLLAMA_TIMEOUT = (4, 180)
INDEX_FORMAT = f"v1:{EMBEDDING_MODEL}:{VECTOR_DIM}:L2:{CHUNK_SIZE}:{OVERLAP}"


class AgentConfig(BaseModel):
    """Validated defaults. Each run receives its own immutable budget."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    max_sub_queries: int = Field(5, ge=1, le=12)
    max_retrieval_retries: int = Field(3, ge=0, le=5)
    max_replanning_attempts: int = Field(2, ge=0, le=5)
    max_answer_revisions: int = Field(2, ge=0, le=3)
    max_graph_steps: int = Field(40, ge=1, le=100)
    max_llm_calls: int = Field(20, ge=0, le=30)
    initial_top_k: int = Field(5, ge=1, le=20)
    max_evidence_chunks: int = Field(CONTEXT_CHUNKS, ge=1, le=40)
    max_context_chars: int = Field(10000, ge=500, le=16000)
    request_timeout: float = Field(180, gt=0, le=300)
    max_execution_seconds: float = Field(300, gt=0, le=900)
    enable_query_decomposition: bool = True
    enable_query_rewriting: bool = True
    enable_dynamic_replanning: bool = True
    enable_answer_verification: bool = True
    native_tool_calling: bool = True


AGENT_CONFIG = AgentConfig()
