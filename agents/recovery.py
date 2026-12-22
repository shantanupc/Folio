"""Target incomplete parts of an existing plan, preserving completed work."""

import re
from collections import Counter
from difflib import SequenceMatcher, get_close_matches

from agents.evidence import ALIASES, label
from agents.planning import terms
from agents.state import Evaluation, Evidence, Task


def rewrite(tasks: list[Task], assessment: Evaluation, attempt: int, limit: int) -> list[Task]:
    pending = []
    for task in tasks:
        if assessment.missing and label(task) not in assessment.missing:
            continue
        if task.page or task.chunk:
            continue  # Never silently substitute a different page or passage.
        keys = terms(task.topic)
        expanded = [ALIASES.get(w, w) for w in keys]
        if attempt == 1:
            words = expanded if keys != expanded else keys + ["definition", "details"]
        elif attempt == 2:
            words = keys + list(assessment.conflicts) + ["examples", "results", "evidence"]
        else:
            words = expanded + ["context", "findings", "exceptions", "constraints", "methods"][:attempt]
        query = " ".join(words)[:4096]
        if query and query.casefold() != task.query.casefold():
            pending.append(task.model_copy(update={"query": query, "tool": "", "after": ""}))
    return pending[:limit]


def replan(pending: list[Task], evaluation: Evaluation, attempt: int) -> list[Task]:
    """Focus on missing facets and check conflicting measurements independently."""
    result = []
    for task in pending:
        facet = task.topic.partition(" — ")[2]
        focus = " ".join(evaluation.conflicts[:3]) or facet
        if not focus:
            focus = "supporting details" if attempt == 1 else "specific examples"
        result.append(task.model_copy(update={"query": f"{focus} {task.query}"[:4096]}))
    return result


def spelling_hint(question: str, pool: dict[str, Evidence]) -> tuple[str, str] | None:
    """Suggest one unambiguous term from scoped hits after a failed short lookup."""
    keys = terms(question)
    if len(keys) != 1 or not re.fullmatch("[a-z]{6,32}", keys[0]):
        return None
    word = keys[0]
    words = Counter()
    titles = set()
    for item in pool.values():
        words.update(terms(item.chunk.text))
        titles.update(terms(item.chunk.filename))
    if word in words or word in titles:
        return None
    candidates = {
        w for w in words.keys() | titles
        if w.isalpha() and w.isascii() and w[0] == word[0] and abs(len(w) - len(word)) <= 2
    }
    closest = get_close_matches(word, candidates, n=2, cutoff=0.86)
    if not closest:
        return None
    match = closest[0]
    if len(closest) > 1:
        # A missing letter in "scheduler" also makes "schedule" look close.
        # Allow a clear winner, but leave near ties for the user to resolve.
        best, second = (SequenceMatcher(None, w, word).ratio() for w in closest)
        if best - second < 0.05:
            return None
    # A heading can itself contain a typo. Prefer a frequently used variant
    # when only a single vowel differs and the passage also contains its stem.
    variants = [
        w for w in candidates
        if len(w) == len(match) and words[w] >= 2 and words[w] > words[match]
        and w[:-2] == match[:-2] and w[-1] == match[-1]
        and w[-2] in "aeiou" and match[-2] in "aeiou" and w[:-1] in words
    ]
    return word, variants[0] if len(variants) == 1 else match
