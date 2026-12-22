"""Sentence-aware, page-bounded windows with precise offsets."""

import re
from dataclasses import dataclass
from uuid import uuid4

from config import CHUNK_SIZE, OVERLAP
from rag.pdf import Box, Page


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    text: str
    start_offset: int
    end_offset: int
    bounding_boxes: list[Box]


def split_page(page: Page, doc_id: str, name: str, size: int = CHUNK_SIZE,
               overlap: int = OVERLAP) -> list[Chunk]:
    """Advance at word boundaries, preferring paragraph and sentence breaks."""
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be nonnegative and smaller than the chunk size.")
    text = page.text
    chunks = []
    start = word = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            lower = start + max(size // 2, overlap + 1)
            for pattern in (r"\n\n|(?<=[.!?])\s", r"\s"):
                breaks = list(re.compile(pattern).finditer(text, lower, end))
                if breaks:
                    end = breaks[-1].start()
                    break
        while word < len(page.words) and page.words[word][1] <= start:
            word += 1
        boxes = []
        for i in range(word, len(page.words)):
            left, right, box = page.words[i]
            if left >= end:
                break
            if start <= left and right <= end:
                boxes.append(box)
        if any(c.isalnum() for c in text[start:end]):
            chunks.append(Chunk(uuid4().hex, doc_id, name, page.number, text[start:end],
                                start, end, boxes))
        if end == len(text):
            break
        start = end - overlap
        boundary = re.search(r"\s+", text[start:end + 1])
        if boundary:
            start += boundary.end()
    return chunks
