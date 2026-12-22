"""Page-local text with offsets into the exact string used for indexing."""

from dataclasses import dataclass

import pymupdf as fitz


class DocumentError(ValueError):
    """An upload that cannot be indexed."""


Box = tuple[float, float, float, float]


@dataclass
class Page:
    number: int
    text: str
    blocks: list[Box]
    words: list[tuple[int, int, Box]]


def read_page(page: fitz.Page) -> Page:
    """Use embedded word rectangles, without guessing locations via substring search."""
    text, words = "", []
    previous = None
    for x0, y0, x1, y1, word, block, line, _ in page.get_text("words", sort=True):
        if previous:
            text += "\n\n" if block != previous[0] else "\n" if line != previous[1] else " "
        start = len(text)
        text += word
        words.append((start, len(text), (x0, y0, x1, y1)))
        previous = (block, line)
    blocks = [b[:4] for b in page.get_text("blocks") if b[6] == 0]
    return Page(page.number + 1, text, blocks, words)


def extract_pages(data: bytes) -> list[Page]:
    """Reject locked and image-only files. Keep blank pages in the numbering."""
    if not data or b"%PDF-" not in data[:1024]:
        raise DocumentError("Empty or unsupported file. Choose a PDF.")
    try:
        with fitz.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise DocumentError("Password protected. Upload an unlocked copy.")
            pages = [read_page(page) for page in pdf]
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError("This PDF is damaged or unreadable.") from exc
    if not any(any(c.isalnum() for c in page.text) for page in pages):
        raise DocumentError("No readable text. Blank or scanned PDFs need selectable text or OCR.")
    return pages


def render_page(data: bytes, number: int, chunk=None, raster: bool = False) -> tuple[bytes, bool]:
    """Export a single page. Draw only verified original word rectangles."""
    with fitz.open(stream=data, filetype="pdf") as source, fitz.open() as preview:
        if not 1 <= number <= len(source):
            raise DocumentError("Page unavailable")
        preview.insert_pdf(source, from_page=number - 1, to_page=number - 1, links=False)
        page = preview[0]
        highlighted = False
        if chunk and chunk.page_number == number and chunk.bounding_boxes:
            original = read_page(source[number - 1])
            expected = [list(box) for left, right, box in original.words
                        if chunk.start_offset <= left and right <= chunk.end_offset]
            if (original.text[chunk.start_offset:chunk.end_offset] == chunk.text
                    and expected == [list(b) for b in chunk.bounding_boxes]
                    and all(fitz.Rect(b).is_valid and not fitz.Rect(b).is_empty for b in expected)):
                shape = page.new_shape()
                for box in expected:
                    shape.draw_rect(fitz.Rect(box))
                shape.finish(color=None, fill=(1, 0.82, 0.15), fill_opacity=0.32)
                shape.commit()
                highlighted = True
        if raster:
            scale = min(1.7, 2200 / max(page.rect.width, page.rect.height))
            return page.get_pixmap(matrix=fitz.Matrix(scale, scale)).tobytes("png"), highlighted
        return preview.tobytes(), highlighted
