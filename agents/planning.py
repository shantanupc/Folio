"""Local intent detection and bounded decomposition without model latency."""

import re

from agents.state import Analysis, Plan, Task
from config import AgentConfig
from rag.retrieval import is_overview

STOP = set(
    """what when which where who why how the are was were and for from this that these those
does did with can you tell about give please based using have has explain describe list show extract
document documents pdf files compare both each versus across between their its than then find
summarize summary overview provide two all they there information details more would could""".split()
)
PAGE = r"\bpage\s*#?\s*(\d{1,8})\b"
CHUNK = r"\bchunk\s+([a-z0-9-]{8,64})\b"


def terms(text: str) -> list[str]:
    words = re.findall(r"[\w]+", text.casefold())
    return list(
        dict.fromkeys(
            w
            for w in words
            if w not in STOP and (len(w) > 2 or w.isdigit() or w in ("ai", "ml", "uk", "us"))
        )
    )


def analyze(question: str, scope: list[str], previous: str = "") -> Analysis:
    q = question.strip().lower().rstrip("?.!")
    follow = bool(
        re.search(r"\b(it|they|those|them|their|its|that one|elaborate|tell me more)\b|^what about", q)
    )
    parts = re.split(
        r"\s*(?:[?;]\s*|\bthen\b|\band\s+(?=what|why|how|where|when|explain|list|compare|describe))",
        question,
        flags=re.I,
    )
    parts = list(dict.fromkeys(p.strip(" ,?.") for p in parts if p.strip(" ,?.")))
    if re.search(r"\b(search|browse|check) (the )?(internet|web|online)|\btoday.s weather\b", q):
        intent = "out-of-scope"
    elif (
        not q
        or re.fullmatch(r"(hello|hi|help|what|explain|more|compare|\?+)", q)
        or (
            follow
            and not previous
            and (not terms(q) or q in ("how does it work", "what does it mean", "what about that"))
        )
    ):
        intent = "ambiguous"
    elif re.search(
        r"\b(metadata|file sizes?|page counts?|how many pages|list (available |the |all )?(documents|files|pdfs))\b",
        q,
    ):
        intent = "metadata"
    elif re.search(
        r"\b(compar\w*|differ\w*|contrast|vs|versus|conflict\w*|similarities|disagree\w*|both|across|each document)\b",
        q,
    ):
        intent = "comparison"
    elif len(parts) > 1:
        intent = "multi-part"
    elif is_overview(q):
        intent = "summary"
    elif follow and previous:
        intent = "follow-up"
    elif re.search(r"\b(analy[sz]\w*|assess|evaluate|implications|why|impact|trade-offs?)\b", q):
        intent = "analytical"
    elif re.search(r"\b(extract|list|identify|page|chunk)\b", q):
        intent = "extraction"
    elif re.match(r"(explain|describe|define|what (is|are)|how (does|do))\b", q):
        intent = "concept"
    else:
        intent = "factual"
    if intent in ("comparison", "analytical"):
        split = re.split(
            r"\b(?:based on|in terms of|with respect to|regarding)\b", question, maxsplit=1, flags=re.I
        )
        if len(split) == 2:
            parts = [
                f"{split[0].strip()} — {aspect.strip(' .?')}"
                for aspect in re.split(r",|\band\b", split[1], flags=re.I)
                if aspect.strip(" .?")
            ]
    parts = list({p.casefold(): p for p in parts}.values())
    if intent == "multi-part" and len(parts) == 1:
        intent = "factual"
    complex_ = intent in ("comparison", "multi-part", "analytical", "summary")
    return Analysis(
        intent=intent,
        complexity="complex" if complex_ else "simple",
        scope=scope,
        required=list(dict.fromkeys(parts)),
        keywords=terms(q),
        entities=re.findall(r"\b[A-Z][\w-]*(?: [A-Z][\w-]*)*", question),
        retrieve=intent not in ("ambiguous", "out-of-scope"),
        decompose=complex_ and len(parts) > 1,
        follow_up=follow and bool(previous),
    )


def make_plan(q: str, a: Analysis, cfg: AgentConfig) -> Plan:
    queries = a.required if a.decompose and cfg.enable_query_decomposition else [q]
    sequential = bool(re.search(r"\bthen\b", q, re.I))
    tasks = []
    for part in queries[: cfg.max_sub_queries]:
        page = re.search(PAGE, part, re.I)
        chunk = re.search(CHUNK, part, re.I)
        tasks.append(
            Task(
                query=part,
                topic=part,
                after=tasks[-1].topic if sequential and tasks else "",
                page=(int(page[1]) or -1) if page else 0,
                chunk=chunk[1] if chunk else "",
            )
        )
    strategy = (
        "sequential"
        if sequential
        else "multi_document"
        if a.intent in ("summary", "comparison")
        else "independent"
        if len(tasks) > 1
        else "direct"
    )
    return Plan(objective=q, strategy=strategy, tasks=tasks)
