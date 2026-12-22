"""Scope vector search before ranking and balance coverage for comparisons."""

import re
import sqlite3

import faiss
import numpy as np

from config import CONTEXT_CHUNKS, TOP_K
from rag.chunking import Chunk
from rag.embeddings import encode
from rag.explanations import wants_explanation
from rag.library import Library, fetch_chunk


def is_overview(question: str) -> bool:
    return bool(re.search(r"\b(summar\w*|overview|key (points|concepts|takeaways)|important facts|"
                          r"study questions|entire|whole|highlights|outline)\b", question, re.I))


def summary_order(pages: dict[int, list[int]], ranked: list[int], limit: int) -> list[int]:
    """Cover page openings across the entire document before adding semantic matches."""
    starts = [ids[0] for ids in pages.values() if ids]
    if len(starts) > limit:
        starts = [starts[round(i * (len(starts) - 1) / max(1, limit - 1))] for i in range(limit)]
    # Prioritize the opening even if the scope includes many other documents.
    return list(dict.fromkeys(starts + ranked))[:limit]


def search(index, query: np.ndarray, allowed: dict[int, str], k: int) -> list[int]:
    return [i for i, _ in scored_search(index, query, allowed, k)]


def scored_search(index, query: np.ndarray, allowed: dict[int, str], k: int) -> list[tuple[int, float]]:
    """Perform exact filtered L2 search with external vector IDs."""
    limit = min(k, len(allowed), index.ntotal)
    if limit <= 0:
        return []
    selector = faiss.IDSelectorBatch(np.asarray(list(allowed), dtype=np.int64))
    distances, ids = index.search(query, limit, params=faiss.SearchParameters(sel=selector))
    return [(int(i), float(d)) for i, d in zip(ids[0], distances[0])
            if i >= 0 and i in allowed and np.isfinite(d)]


def retrieve(db: sqlite3.Connection, library: Library, chat: int, scope: list[str],
             question: str) -> list[Chunk]:
    groups = {}
    for doc in dict.fromkeys(scope):
        ids = dict(db.execute("""SELECT vector_id,id FROM chunks JOIN membership USING(doc)
                                 WHERE chat=? AND doc=? ORDER BY vector_id""", (chat, doc)))
        if ids and library.available(doc):
            groups[doc] = ids
    if not groups:
        return []
    index = library.store.get(db)
    all_ids = {v: cid for ids in groups.values() for v, cid in ids.items()}
    overview = is_overview(question)
    compare = bool(re.search(r"compar|differ|similar|conflict|contrast|across|each|both|versus|disagree", question, re.I))
    query = encode([question])
    if wants_explanation(question) and not overview and not compare:
        # Lead with the best definition, then allow other files to supply examples.
        best = search(index, query, all_ids, TOP_K)
        chosen = best[:1]
        if chosen:
            # A definition often continues into the next window on the same page.
            row = db.execute("""SELECT following.vector_id FROM chunks first JOIN chunks following
                                ON first.doc=following.doc AND first.page=following.page
                                WHERE first.vector_id=? AND following.start>first.start
                                ORDER BY following.start LIMIT 1""", (chosen[0],)).fetchone()
            if row and row[0] in all_ids:
                chosen.append(row[0])
        for ids in groups.values():
            if len(chosen) >= TOP_K * 2:
                break
            if not any(i in ids for i in chosen):
                chosen.extend(search(index, query, ids, 1))
        chosen = list(dict.fromkeys(chosen + best))[:max(len(chosen), TOP_K)]
    elif overview and not compare and len(all_ids) > CONTEXT_CHUNKS:
        # Allocate fairly, returning unused slots from short documents to longer ones.
        quotas = dict.fromkeys(groups, 0)
        for doc in [d for i in range(CONTEXT_CHUNKS) for d in groups
                    if i < len(groups[d])][:CONTEXT_CHUNKS]:
            quotas[doc] += 1
        chosen = []
        for doc, ids in groups.items():
            pages = {}
            for page, vector in db.execute("SELECT page,vector_id FROM chunks WHERE doc=? ORDER BY vector_id", (doc,)):
                pages.setdefault(page, []).append(vector)
            ranked = search(index, query, ids, CONTEXT_CHUNKS)
            chosen.extend(sorted(summary_order(pages, ranked, quotas[doc])))
    elif compare or len(all_ids) <= CONTEXT_CHUNKS:
        # Round-robin prevents a long document from crowding out shorter ones.
        lists = []
        for ids in groups.values():
            local = search(index, query, ids, CONTEXT_CHUNKS)
            if len(all_ids) <= CONTEXT_CHUNKS:
                local = list(ids)
            lists.append(local)
        chosen = [ls[i] for i in range(CONTEXT_CHUNKS) for ls in lists if i < len(ls)]
    else:
        chosen = search(index, query, all_ids, TOP_K * 2)
    result = []
    for vector in chosen[:CONTEXT_CHUNKS]:
        chunk = fetch_chunk(db, chat, all_ids[vector])
        if chunk:
            result.append(chunk)
    return result
