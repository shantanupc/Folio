"""Local single-user chat storage. Load document data only when opening a chat."""

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from rag.chunking import Chunk
from rag.library import SCHEMA, Document, Library, fetch_chunk
from rag.retrieval import retrieve


@dataclass
class Turn:
    question: str
    answer: str
    sources: dict[str, str] = field(default_factory=dict)
    legacy: list[str] = field(default_factory=list)
    trace: dict = field(default_factory=dict)


@dataclass
class Conversation:
    id: int
    documents: list[Document]
    turns: list[Turn]


@dataclass(frozen=True)
class ChatInfo:
    id: int
    title: str
    filename: str
    count: int


class History:
    """Keep the original file, extracted content and vectors separate from small updates."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.library = Library(path.parent)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS preferences (
                    key TEXT PRIMARY KEY, value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL, filename TEXT NOT NULL, size INTEGER NOT NULL,
                    pdf BLOB, content TEXT NOT NULL, chunks TEXT NOT NULL, vectors BLOB NOT NULL,
                    updated TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY, chat_id INTEGER NOT NULL REFERENCES chats ON DELETE CASCADE,
                    question TEXT NOT NULL, answer TEXT NOT NULL, sources TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS turns_by_chat ON turns(chat_id);
            """ + SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Commit each operation atomically and release the connection on reruns."""
        db = sqlite3.connect(self.path, timeout=90)
        try:
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def preferred_model(self) -> str | None:
        """Read the most recent explicit model choice for this local workspace."""
        with self.connect() as db:
            row = db.execute("SELECT value FROM preferences WHERE key='ollama_model'").fetchone()
            return row[0] if row else None

    def save_model(self, name: str) -> None:
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO preferences(key, value) VALUES ('ollama_model', ?)", (name,))

    def list_chats(self) -> list[ChatInfo]:
        with self.connect() as db:
            rows = db.execute("""
                SELECT id, title, CASE WHEN length(content)>0 THEN filename ELSE
                    (SELECT count(*) FROM membership WHERE chat=chats.id) || ' PDFs' END, (SELECT count(*) FROM turns WHERE chat_id = chats.id)
                FROM chats ORDER BY updated DESC, id DESC
            """)
            return [ChatInfo(*row) for row in rows]

    def add(self, chat: int | None, name: str, data: bytes, progress=lambda *_: None) -> tuple[int, str]:
        """Create a chat only if its first document succeeds."""
        name = Path(name.replace("\\", "/")).name
        with self.connect() as db:
            if chat is None:
                chat = db.execute("""INSERT INTO chats(title,filename,size,content,chunks,vectors)
                                     VALUES(?,?,0,'','[]',X'')""", (Path(name).stem[:100], name)).lastrowid
            message = self.library.add(db, chat, name, data, progress)
            db.execute("UPDATE chats SET updated=CURRENT_TIMESTAMP WHERE id=?", (chat,))
            return chat, message

    def load(self, chat_id: int) -> Conversation:
        """Convert pre-library chats once. Retain old passages without inventing page numbers."""
        with self.connect() as db:
            row = db.execute("SELECT filename,pdf,chunks FROM chats WHERE id=?", (chat_id,)).fetchone()
            if not row:
                raise LookupError("Chat no longer exists")
            name, pdf, previous = row
            old_chunks = json.loads(previous)
            if pdf:
                self.library.add(db, chat_id, name, pdf)
                db.execute("""UPDATE chats SET pdf=NULL,content='',size=0,vectors=X'',
                              chunks='[]' WHERE id=?""", (chat_id,))
            turns = []
            for tid, q, a, raw in db.execute("SELECT id,question,answer,sources FROM turns WHERE chat_id=? ORDER BY id", (chat_id,)):
                data = json.loads(raw)
                if isinstance(data, list):
                    data = {"legacy": [old_chunks[i] for i in data if 0 <= i < len(old_chunks)]}
                    db.execute("UPDATE turns SET sources=? WHERE id=?", (json.dumps(data), tid))
                turns.append(Turn(q, a, **data))
            return Conversation(chat_id, self.library.documents(db, chat_id), turns)

    def search(self, chat: int, scope: list[str], question: str) -> list[Chunk]:
        with self.connect() as db:
            return retrieve(db, self.library, chat, scope, question)

    def resolve(self, chat: int, chunk_id: str) -> Chunk | None:
        with self.connect() as db:
            chunk = fetch_chunk(db, chat, chunk_id)
            return chunk if chunk and self.library.available(chunk.document_id) else None

    def remove(self, chat: int, doc: str | None = None, *, delete_chat=False) -> None:
        with self.connect() as db:
            if delete_chat:
                db.execute("DELETE FROM chats WHERE id=?", (chat,))
            elif doc is None:
                db.execute("DELETE FROM membership WHERE chat=?", (chat,))
            else:
                db.execute("DELETE FROM membership WHERE chat=? AND doc=?", (chat, doc))
            paths = self.library.purge(db)
        with self.connect() as db:
            for path in paths:
                if not db.execute("SELECT 1 FROM documents WHERE hash=?", (path.stem,)).fetchone():
                    path.unlink(missing_ok=True)

    def append(self, chat_id: int, turn: Turn) -> None:
        with self.connect() as db:
            db.execute("INSERT INTO turns(chat_id, question, answer, sources) VALUES (?, ?, ?, ?)",
                       (chat_id, turn.question, turn.answer, json.dumps({"sources": turn.sources, "trace": turn.trace})))
            db.execute("UPDATE chats SET updated=CURRENT_TIMESTAMP WHERE id=?", (chat_id,))

    def rename(self, chat_id: int, title: str) -> None:
        title = title.strip()
        if not 1 <= len(title) <= 100:
            raise ValueError("Enter a chat name between 1 and 100 characters.")
        with self.connect() as db:
            db.execute("UPDATE chats SET title=? WHERE id=?", (title, chat_id))

    def clear(self, chat_id: int) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM turns WHERE chat_id=?", (chat_id,))

    def delete(self, chat_id: int) -> None:
        self.remove(chat_id, delete_chat=True)
