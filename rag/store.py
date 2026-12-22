"""Versioned FAISS cache. SQLite vector rows are the recovery source."""

import hashlib
import logging
import sqlite3
from tempfile import NamedTemporaryFile
from pathlib import Path

import faiss
import numpy as np

from config import EMBEDDING_MODEL, INDEX_FORMAT, VECTOR_DIM
from rag.embeddings import encode


def atomic_write(path: Path, data: bytes) -> None:
    """Publish owner-only files without following a user-controlled temporary name."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


class VectorStore:
    def __init__(self, root: Path):
        root.mkdir(mode=0o700, exist_ok=True)
        self.path = root / "library.faiss"
        self.index = None
        self.signature = None
        self.notice = ""

    def save(self, db: sqlite3.Connection, index: faiss.IndexIDMap2) -> None:
        """Publish a complete snapshot. A rolled-back SQL transaction invalidates its digest."""
        raw = faiss.serialize_index(index).tobytes()
        digest = hashlib.sha256(raw).hexdigest()
        atomic_write(self.path, raw)
        db.execute("REPLACE INTO index_info VALUES (1,?,?,?)", (INDEX_FORMAT, EMBEDDING_MODEL, digest))
        stat = self.path.stat()
        self.signature = (digest, stat.st_mtime_ns, stat.st_size)
        self.index = index

    def get(self, db: sqlite3.Connection) -> faiss.IndexIDMap2:
        info = db.execute("SELECT format,model,digest FROM index_info").fetchone()
        if self.path.exists() and info and info[0] == INDEX_FORMAT and info[1] == EMBEDDING_MODEL:
            stat = self.path.stat()
            signature = (info[2], stat.st_mtime_ns, stat.st_size)
            if self.signature == signature:
                return self.index
            raw = self.path.read_bytes()
            if hashlib.sha256(raw).hexdigest() == info[2]:
                try:
                    index = faiss.deserialize_index(np.frombuffer(raw, dtype="uint8"))
                    ids = [r[0] for r in db.execute("SELECT vector_id FROM chunks ORDER BY vector_id")]
                    if (isinstance(index, faiss.IndexIDMap2) and index.d == VECTOR_DIM
                            and index.metric_type == faiss.METRIC_L2
                            and sorted(faiss.vector_to_array(index.id_map).tolist()) == ids):
                        self.index, self.signature = index, signature
                        return index
                except (RuntimeError, ValueError):
                    logging.warning("Invalid FAISS snapshot")
        index = faiss.IndexIDMap2(faiss.IndexFlatL2(VECTOR_DIM))
        rows = db.execute("SELECT vector_id,body,vector FROM chunks ORDER BY vector_id").fetchall()
        if rows:
            ids = np.array([r[0] for r in rows], dtype=np.int64)
            if (info and info[1] != EMBEDDING_MODEL) or any(len(r[2]) != VECTOR_DIM * 4 for r in rows):
                vectors = encode([r[1] for r in rows])
                db.executemany("UPDATE chunks SET vector=? WHERE vector_id=?",
                               [(v.tobytes(), int(i)) for i, v in zip(ids, vectors)])
            else:
                vectors = np.vstack([np.frombuffer(r[2], dtype=np.float32) for r in rows])
            index.add_with_ids(vectors, ids)
            self.notice = "Search index recovered from saved document data."
        self.save(db, index)
        return index
