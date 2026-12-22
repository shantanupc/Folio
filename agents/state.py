"""Request-local contracts. The database, index and clients stay outside graph state."""

import operator
from dataclasses import dataclass
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

from rag.chunking import Chunk
from rag.citations import Generation, Response


class Analysis(BaseModel):
    intent: Literal[
        "factual",
        "concept",
        "summary",
        "comparison",
        "extraction",
        "multi-part",
        "analytical",
        "ambiguous",
        "follow-up",
        "out-of-scope",
        "metadata",
    ]
    complexity: Literal["simple", "complex"]
    keywords: list[str]
    entities: list[str]
    required: list[str]
    scope: list[str]
    retrieve: bool
    decompose: bool
    follow_up: bool = False


class Task(BaseModel):
    query: str = Field(min_length=1, max_length=4096)
    topic: str
    doc: str = ""
    after: str = ""
    tool: str = ""
    page: int = 0
    chunk: str = ""


class Plan(BaseModel):
    objective: str
    strategy: Literal["direct", "multi_document", "sequential", "independent"]
    tasks: list[Task]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    squared_l2: float | None = None


@dataclass(frozen=True)
class Origin:
    query: str
    topic: str
    attempt: int
    squared_l2: float | None
    relevant: bool


@dataclass(frozen=True)
class Evidence:
    chunk: Chunk
    origins: tuple[Origin, ...]
    relevant: bool = False


class Evaluation(BaseModel):
    covered: list[str] = []
    missing: list[str] = []
    irrelevant: list[str] = []
    conflicts: list[str] = []
    sufficient: bool = False


class Verification(BaseModel):
    unsupported: list[int] = []
    missing: list[str] = []
    invalid: list[str] = []


@dataclass(frozen=True)
class CheckedDraft:
    response: Response
    context: dict[str, Chunk]
    verification: Verification


class AgentState(TypedDict, total=False):
    original: str
    question: str
    spelling: tuple[str, str]
    scope: list[str]
    analysis: Analysis
    plan: Plan
    pending: list[Task]
    completed: Annotated[list[Task], operator.add]
    executed: Annotated[list[str], operator.add]
    events: Annotated[list[dict], operator.add]
    evidence: dict[str, Evidence]
    context: dict[str, Chunk]
    evaluation: Evaluation
    verification: Verification
    retries: int
    replans: int
    revisions: int
    previous_checked: CheckedDraft | None
    draft: Generation
    response: Response
    targets: list[Task]
    feedback: str
    failures: int
    calls: int
    answer: str
    refs: dict[str, str]
    status: str
    route: str
