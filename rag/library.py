"""Content-addressed PDF storage, chat membership and transactional vector updates."""

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from rag.chunking import Chunk, split_page
from rag.embeddings import encode
from rag.pdf import DocumentError, extract_pages
from rag.store import VectorStore, atomic_write

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    hash TEXT PRIMARY KEY, name TEXT NOT NULL, size INTEGER, pages INTEGER,
    path TEXT, uploaded TEXT DEFAULT CURRENT_TIMESTAMP, status TEXT, skipped TEXT
);
CREATE TABLE IF NOT EXISTS membership (
    chat INTEGER REFERENCES chats ON DELETE CASCADE,
    doc TEXT REFERENCES documents ON DELETE CASCADE, PRIMARY KEY(chat,doc)
);
CREATE TABLE IF NOT EXISTS pages (
    doc TEXT REFERENCES documents ON DELETE CASCADE, number INTEGER, body TEXT,
    blocks TEXT, PRIMARY KEY(doc,number)
);
CREATE TABLE IF NOT EXISTS chunks (
    vector_id INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE, doc TEXT, page INTEGER,
    body TEXT, start INTEGER, end INTEGER, boxes TEXT, vector BLOB,
    FOREIGN KEY(doc,page) REFERENCES pages(doc,number) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc);
CREATE TABLE IF NOT EXISTS index_info (id INTEGER PRIMARY KEY, format TEXT, model TEXT, digest TEXT);
"""


@dataclass(frozen=True)
class Document:
    id: str
    name: str
    size: int
    pages: int
    count: int
    status: str
    skipped: str
    uploaded: str


class Library:
    def __init__(self, root: Path):
        self.folder = root / "documents"
        self.folder.mkdir(mode=0o700, exist_ok=True)
        self.verified = {}
        self.store = VectorStore(root / "indexes")

    def path(self, digest: str) -> Path:
        if not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("Invalid document ID")
        return self.folder / (digest + ".pdf")

    def read(self, digest: str) -> bytes:
        data = self.path(digest).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise OSError("PDF checksum mismatch")
        return data

    def available(self, digest: str) -> bool:
        """Verify changed files once, including after a restart."""
        try:
            stat = self.path(digest).stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
            if self.verified.get(digest) != stamp:
                self.read(digest)
                self.verified[digest] = stamp
            return True
        except OSError:
            return False

    def add(self, db: sqlite3.Connection, chat: int, name: str, data: bytes,
            progress: Callable = lambda *_: None) -> str:
        """Serialize duplicate checks and index mutations under a SQLite writer lock."""
        digest = hashlib.sha256(data).hexdigest()
        path = self.path(digest)
        known = db.execute("SELECT 1 FROM documents WHERE hash=?", (digest,)).fetchone()
        if known:
            message = "Duplicate PDF. Already in this library."
            if not db.execute("SELECT 1 FROM membership WHERE chat=? AND doc=?", (chat, digest)).fetchone():
                message = "Reused the saved PDF and its index."
            try:
                self.read(digest)
            except OSError:
                atomic_write(path, data)
                message = "Restored the saved PDF without re-indexing."
        else:
            progress(10, "Extracting pages")
            pages = extract_pages(data)
            progress(25, "Splitting text by page")
            chunks = [chunk for page in pages for chunk in split_page(page, digest, name)]
            if not chunks:
                raise DocumentError("No indexable passages.")
            indexed = {c.page_number for c in chunks}
            skipped = ", ".join(str(p.number) for p in pages if p.number not in indexed)
            progress(45, "Generating embeddings")
            vectors = encode([c.text for c in chunks])
            if len(vectors) != len(chunks) or not np.isfinite(vectors).all():
                raise ValueError("Invalid embeddings")
            progress(85, "Updating search index")
            index = self.store.get(db)
            db.execute("""INSERT INTO documents(hash,name,size,pages,path,status,skipped)
                          VALUES(?,?,?,?,?,?,?)""",
                       (digest, name, len(data), len(pages), f"documents/{path.name}",
                        "Partial" if skipped else "Indexed", skipped))
            db.executemany("INSERT INTO pages VALUES(?,?,?,?)",
                           [(digest, p.number, p.text, json.dumps(p.blocks)) for p in pages])
            ids = []
            for chunk, vector in zip(chunks, vectors):
                row = db.execute("""INSERT INTO chunks(id,doc,page,body,start,end,boxes,vector)
                                    VALUES(?,?,?,?,?,?,?,?)""",
                                 (chunk.chunk_id, digest, chunk.page_number, chunk.text,
                                  chunk.start_offset, chunk.end_offset,
                                  json.dumps(chunk.bounding_boxes), vector.tobytes()))
                ids.append(row.lastrowid)
            self.store.signature = None
            index.add_with_ids(vectors, np.asarray(ids, dtype=np.int64))
            self.store.save(db, index)
            atomic_write(path, data)
            message = f"No readable text on pages {skipped}. They were skipped." if skipped else "Indexed"
        db.execute("INSERT OR IGNORE INTO membership VALUES(?,?)", (chat, digest))
        return message

    def documents(self, db: sqlite3.Connection, chat: int) -> list[Document]:
        rows = db.execute("""SELECT hash,name,size,pages,(SELECT count(*) FROM chunks WHERE doc=hash),
                            status,skipped,uploaded FROM documents JOIN membership ON hash=doc
                            WHERE chat=? ORDER BY membership.rowid""", (chat,))
        return [Document(*row) for row in rows]

    def purge(self, db: sqlite3.Connection) -> list[Path]:
        """Remove only documents no longer linked to any saved chat."""
        unused = [r[0] for r in db.execute("SELECT hash FROM documents EXCEPT SELECT doc FROM membership")]
        if not unused:
            return []
        index = self.store.get(db)
        ids = [r[0] for r in db.execute("SELECT vector_id FROM chunks WHERE doc NOT IN (SELECT doc FROM membership)")]
        self.store.signature = None
        index.remove_ids(np.asarray(ids, dtype=np.int64))
        db.executemany("DELETE FROM documents WHERE hash=?", [(d,) for d in unused])
        self.store.save(db, index)
        return [self.path(d) for d in unused]


def fetch_chunk(db: sqlite3.Connection, chat: int, chunk_id: str) -> Chunk | None:
    """Resolve only chunks that still belong to this chat and a valid page."""
    row = db.execute("""SELECT c.id,c.doc,d.name,c.page,c.body,c.start,c.end,c.boxes
                        FROM chunks c JOIN documents d ON c.doc=d.hash
                        JOIN membership m ON m.doc=c.doc JOIN pages p ON p.doc=c.doc AND p.number=c.page
                        WHERE m.chat=? AND c.id=? AND c.page BETWEEN 1 AND d.pages""",
                     (chat, chunk_id)).fetchone()
    return Chunk(*row[:-1], json.loads(row[-1])) if row else None
