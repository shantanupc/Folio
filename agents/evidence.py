"""Combine scored passages, assess coverage and retain diverse supporting contexts."""

import re

from agents.planning import terms
from agents.state import Evaluation, Evidence, Hit, Origin, Task
from rag.citations import clean_text

ALIASES = {
    "svm": "support vector machine",
    "cnn": "convolutional neural network",
    "llm": "large language model",
    "ai": "artificial intelligence",
    "disadvantages": "limitations drawbacks weaknesses",
    "advantages": "benefits strengths",
    "accuracy": "performance precision",
    "applications": "uses examples",
    "venue": "location place",
    "cost": "price fee",
    "date": "schedule time",
    "risks": "hazards threats",
    "revenue": "income sales",
}


ASPECTS = {"advantages", "disadvantages", "accuracy", "applications", "cost", "date", "risks", "revenue"}


def matches(topic: str, text: str) -> bool:
    """A lexical coverage check on already retrieved hits, never a search score."""
    words = set(terms(text))

    def found(w: str) -> bool:
        if w in words or w.removesuffix("s") in words or w + "s" in words:
            return True
        if w not in ALIASES:
            return False
        aliases = set(ALIASES[w].split())
        if w in ("svm", "cnn", "llm", "ai"):
            return aliases <= words
        return bool(aliases & words)

    for part in topic.split(" — "):
        keys = terms(part)
        if keys and not any(map(found, keys)):
            return False
        # The subject alone cannot establish coverage of a requested aspect.
        if any(not found(k) for k in keys if k in ASPECTS):
            return False
    return True


def merge(
    pool: dict[str, Evidence], hits: list[Hit], task: Task, attempt: int, limit: int, broad: bool = False
) -> None:
    """Keep one record per chunk, with independent provenance for every search."""
    for h in hits:
        c = h.chunk
        old = pool.get(c.chunk_id, Evidence(c, ()))
        body = clean_text(c.text)
        relevant = bool(body) and (
            broad
            or matches(task.topic, body)
            or (
                " — " not in task.topic
                and not ASPECTS.intersection(terms(task.topic))
                and h.squared_l2 is not None
                and 0 < h.squared_l2 < 0.85
            )
        )
        origin = Origin(task.query, task.topic, attempt, h.squared_l2, relevant)
        if origin in old.origins:
            continue
        pool[c.chunk_id] = Evidence(c, old.origins + (origin,), old.relevant or relevant)
    if len(pool) > limit:
        keep = prioritize(pool, limit)
        pool.clear()
        pool.update(keep)


def prioritize(pool: dict[str, Evidence], limit: int, chars: int | None = None) -> dict[str, Evidence]:
    """Prefer uncovered documents and topics before extra hits in retrieval order."""
    remaining = list(pool.values())
    chosen, docs, topics = {}, set(), set()

    def priority(e):
        return (
            e.relevant,
            e.chunk.document_id not in docs,
            any(o.relevant and o.topic not in topics for o in e.origins),
        )

    while remaining and len(chosen) < limit:
        item = max(remaining, key=priority)
        remaining.remove(item)
        if chars is not None:
            if len(item.chunk.text) > chars:
                continue
            chars -= len(item.chunk.text)
        chosen[item.chunk.chunk_id] = item
        docs.add(item.chunk.document_id)
        topics.update(o.topic for o in item.origins if o.relevant)
    return chosen


def evaluate(pool: dict[str, Evidence], tasks: list[Task]) -> Evaluation:
    """Check per-document topic coverage and flag differing values for review."""
    result = Evaluation()
    values = {}
    for cid, e in pool.items():
        if not e.relevant:
            result.irrelevant.append(cid)
            continue
        for key, value in re.findall(
            r"(?im)\b([\w ]{2,40}?)\s*(?:is |: | = )([\d.]+%?|yes|no)\b", e.chunk.text
        ):
            key = key.strip().lower()
            doc = e.chunk.document_id
            if (
                key in values
                and values[key][0] != doc
                and values[key][1] != value
                and key not in result.conflicts
            ):
                result.conflicts.append(key)
            values[key] = (doc, value)
    for t in tasks:
        covered = any(
            e.relevant
            and (not t.doc or e.chunk.document_id == t.doc)
            and any(o.topic == t.topic and o.relevant for o in e.origins)
            for e in pool.values()
        )
        key = label(t)
        (result.covered if covered else result.missing).append(key)
    result.sufficient = bool(result.covered) and not result.missing and not result.conflicts
    return result


def label(task: Task) -> str:
    return task.topic + (f" ({task.doc[:8]})" if task.doc else "")
