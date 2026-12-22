"""Structured generation and referential integrity, not factual entailment."""

import json
import re
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from rag.chunking import Chunk


class Statement(BaseModel):
    """One Markdown paragraph with its supporting excerpt labels."""

    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    sources: list[str] = Field(min_length=1)


class Generation(BaseModel):
    statements: list[Statement] = Field(max_length=24)


class Citation(BaseModel):
    reference: StrictInt = Field(gt=0)
    source_id: str


class Response(BaseModel):
    answer: str
    citations: list[Citation]


def context_for(chunks: list[Chunk]) -> dict[str, Chunk]:
    return {f"SOURCE_{i}": chunk for i, chunk in enumerate(chunks, 1)}


def clean_text(text: str) -> str:
    """Exclude page furniture from generation, without changing stored citation offsets."""
    lines = []
    for line in text.splitlines():
        if re.search(r"(?i)(?:©|\b(?:\d[ -]?){10}\b).*?\bpage\s*\d+\s*$", line):
            continue
        if re.fullmatch(r"(?i)\s*(?:page\s+\d+(?:\s+of\s+\d+)?|Marvellous Infosystems\s*:.*)\s*", line):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def same_claim(left: str, right: str) -> bool:
    """Ignore cosmetic differences, but retain different figures, polarity and qualifiers."""
    def tokens(text: str) -> list[str]:
        text = re.sub(r"^(?:a|an|the)\s+", "", text.strip().casefold())
        return re.findall(r"\d+(?:\.\d+)?|\w+|[+%−<>-]", text)

    a, b = tokens(left), tokens(right)
    if a == b:
        return True
    if len(a) < 4 or a[1:] != b[1:]:
        return False
    # Only vary the opening verb when the entire remainder is identical.
    def stems(word: str) -> set[str]:
        base = word.removesuffix("ing")
        if base != word and len(base) >= 3:
            return {base, base + "e"}
        return {word, word.removesuffix("s")}

    return bool(stems(a[0]) & stems(b[0]))


def format_context(context: dict[str, Chunk]) -> str:
    """Encode each excerpt independently to keep document data separate from instructions."""
    return "\n".join(f"[{key}] " + json.dumps({
        "document": chunk.filename, "document_id": chunk.document_id[:8],
        "page": chunk.page_number, "content": clean_text(chunk.text)
    }, ensure_ascii=False) for key, chunk in context.items())


# Ollama may echo a structured label as a parenthetical or bracketed citation.
# Match whole markers at sentence boundaries, never ordinary numbers or links.
_ECHO = re.compile(
    r"[ \t]*(?:\(\s*(SOURCE_\d+)\s*\)|\[\s*(SOURCE_\d+)\s*\])"
    r"(?=[ \t]*(?:[.,!?;:]|\n|$|\[SOURCE_|\(SOURCE_))"
)


def normalize_labels(draft: Generation, context: dict[str, Chunk]) -> Generation:
    """Strip only redundant labels already assigned to this claim and in scope."""
    statements = []
    for claim in draft.statements:
        allowed = set(claim.sources).intersection(context)

        def remove_echo(match: re.Match) -> str:
            label = match[1] or match[2]
            return "" if label in allowed else match[0]

        text = _ECHO.sub(remove_echo, claim.text).strip()
        if text and text not in ("**Example**", "**How it works**"):
            statements.append(Statement(text=text, sources=claim.sources))
    return Generation(statements=statements)


def assemble(generation: Generation, context: dict[str, Chunk] | None = None) -> Response:
    """Number referenced sources in first-use order, reusing numbers across statements."""
    if context:
        generation = normalize_labels(generation, context)
    refs = {}
    paragraphs = []
    # Small local models sometimes repeat a claim with different source lists.
    claims: dict[str, list[str]] = {}
    for claim in generation.statements:
        text = clean_text(claim.text)
        if not text:
            continue
        key = next((old for old in claims if old == text or (
            len(text.split()) >= 4 and "\n" not in text and same_claim(old, text)
        )), text)
        claims.setdefault(key, []).extend(claim.sources)
    for text, source_ids in claims.items():
        if not text or re.search(r"\[\s*\d|SOURCE_\d", text, re.I):
            raise ValueError("Unexpected inline labels in claim text")
        labels = list(dict.fromkeys(source_ids))
        if context:
            if any(label not in context for label in labels):
                raise ValueError("Unknown source")
            # When the model quotes a complete sentence verbatim, anchor it to that exact text.
            quote = text.removeprefix("- ")
            exact = [label for label, c in context.items()
                     if len(quote) >= 20 and quote in " ".join(c.text.split())]
            if len(exact) == 1:
                labels = exact
        numbers = [refs.setdefault(key, len(refs) + 1) for key in labels]
        paragraphs.append(text + " " + " ".join(f"[{n}]" for n in numbers))
    return Response(answer="\n\n".join(paragraphs) or "I couldn't find enough evidence in the retrieved passages.",
                    citations=[Citation(reference=n, source_id=key) for key, n in refs.items()])


def validate(response: Response, context: dict[str, Chunk],
             resolve: Callable[[str], Chunk | None]) -> dict[str, str]:
    """Only accept a one-to-one mapping to still-available scoped chunks."""
    mapped = {}
    for ref in response.citations:
        chunk = context.get(ref.source_id)
        if chunk is None or chunk.page_number < 1 or resolve(chunk.chunk_id) != chunk:
            raise ValueError("Unknown or unavailable source")
        key = str(ref.reference)
        if mapped.setdefault(key, chunk.chunk_id) != chunk.chunk_id:
            raise ValueError("Conflicting reference numbers")
    inline = set(re.findall(r"\[(\d+)\]", response.answer))
    if inline != set(mapped) or len(set(mapped.values())) != len(mapped):
        raise ValueError("Inline references and source list disagree")
    return mapped
