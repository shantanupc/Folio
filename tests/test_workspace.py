"""Persistent library and chat integration using actual PDF files and FAISS."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf as fitz

from config import VECTOR_DIM
from history import History, Turn
from rag.pdf import DocumentError
from ui.workspace import Workspace


def pdf(*pages, encrypted=False):
    with fitz.open() as doc:
        for text in pages:
            page = doc.new_page()
            if text:
                page.insert_textbox((20, 20, 570, 800), text)
            else:
                page.draw_rect((10, 10, 100, 100))
        if encrypted:
            return doc.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="test", user_pw="locked")
        return doc.tobytes()


def encode(texts):
    matrix = np.zeros((len(texts), VECTOR_DIM), dtype=np.float32)
    for row, text in zip(matrix, texts):
        row[0] = float("Lisbon" in text)
    return matrix


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "data" / "history.sqlite3"
        self.h = History(self.path)
        self.encoder = self.enterContext(patch("rag.library.encode", side_effect=encode))
        self.enterContext(patch("rag.retrieval.encode", side_effect=encode))
        self.a = pdf("Report", "Lisbon", "")
        self.b = pdf("Seoul")

    def test_batch_duplicate_and_scope(self):
        chat, warning = self.h.add(None, "same.pdf", self.a)
        self.assertIn("skipped", warning)
        self.assertIn("Duplicate", self.h.add(chat, "copy.pdf", self.a)[1])
        for data in [b"", b"%PDF-broken", b"not PDF", pdf(""), pdf("Private", encrypted=True)]:
            with self.assertRaises(DocumentError):
                self.h.add(chat, "bad.pdf", data)
        self.h.add(chat, "same.pdf", self.b)
        self.assertEqual(self.encoder.call_count, 2)
        first, second = self.h.load(chat).documents
        self.assertNotEqual(first.id, second.id)
        self.assertEqual(first.pages, 3)
        self.assertEqual(self.h.search(chat, [], "Lisbon"), [])
        both = self.h.search(chat, [first.id, second.id], "Compare")
        self.assertEqual(len(both), 3)
        self.assertEqual(self.h.search(chat, [second.id], "Lisbon")[0].text, "Seoul")
        self.h.remove(chat, first.id)
        self.assertIsNone(self.h.resolve(chat, both[0].chunk_id))
        self.assertEqual(len(self.h.search(chat, [first.id, second.id], "Compare")), 1)
        self.h.remove(chat)
        self.assertEqual(self.h.search(chat, [second.id], "Seoul"), [])

    def test_restart_recovery_and_shared_deletion(self):
        chat, _ = self.h.add(None, "one.pdf", self.a)
        other, _ = self.h.add(None, "renamed.pdf", self.a)
        self.assertEqual(self.encoder.call_count, 1)
        doc = self.h.load(chat).documents[0]
        self.h.delete(chat)
        reopened = History(self.path)
        self.assertEqual(reopened.library.read(doc.id), self.a)
        search = lambda: reopened.search(other, [doc.id], "Lisbon")
        chunks = search()
        self.assertEqual(chunks[1].page_number, 2)
        self.assertTrue(chunks[1].bounding_boxes)
        store = reopened.library.store
        store.path.write_bytes(b"corrupt")
        self.assertEqual(search(), chunks)
        store.path.unlink()
        self.assertEqual(search(), chunks)
        with reopened.connect() as db:
            db.execute("UPDATE index_info SET format='obsolete'")
        self.assertEqual(search(), chunks)
        self.assertEqual(self.encoder.call_count, 1)
        reopened.delete(other)
        self.assertFalse(reopened.library.path(doc.id).exists())

    def test_chat_lifecycle(self):
        chat, _ = self.h.add(None, "one.pdf", self.a)
        w = Workspace(self.h)
        w.restore(chat)
        w.append(Turn("Question", "Answer"))
        w.switch()
        self.assertIsNone(w.active)
        with self.assertRaises(ValueError):
            self.h.rename(chat, "  ")
        self.h.rename(chat, "Alice's report")
        self.assertEqual(self.h.list_chats()[0].title, "Alice's report")
        w.restore(chat)
        self.assertEqual(w.active.turns[0].answer, "Answer")
        w.clear()
        self.assertFalse(self.h.load(chat).turns)
        w.delete(chat)
        self.assertIsNone(w.active)
        with self.assertRaises(sqlite3.IntegrityError):
            self.h.append(chat, Turn("stale", "turn"))

    def test_migrate_old_pdf_and_passages(self):
        with self.h.connect() as db:
            db.execute("INSERT INTO chats(title,filename,size,pdf,content,chunks,vectors) VALUES(?,?,?,?,?,?,?)",
                       ("old", "old.pdf", len(self.a), self.a, "Report", json.dumps(["Report"]), b""))
            db.execute("INSERT INTO turns(chat_id,question,answer,sources) VALUES(1,'q','a','[0]')")
        for _ in range(2):
            self.assertEqual(self.h.load(1).turns[0].legacy, ["Report"])
        self.assertEqual(self.encoder.call_count, 1)

    def test_persistent_per_turn_sources_and_missing_pdf(self):
        chat, _ = self.h.add(None, "same.pdf", self.a)
        self.h.add(chat, "same.pdf", self.b)
        a, b = self.h.load(chat).documents
        first = self.h.search(chat, [a.id], "summary")[1]
        second = self.h.search(chat, [b.id], "summary")[0]
        for chunk in (first, second):
            self.h.append(chat, Turn("Where?", "Here [1]", {"1": chunk.chunk_id}))
        restored = History(self.path)
        turns = restored.load(chat).turns
        self.assertEqual([restored.resolve(chat, t.sources["1"]).text for t in turns],
                         ["Lisbon", "Seoul"])
        restored.library.path(a.id).write_bytes(b"bad")
        self.assertIsNone(restored.resolve(chat, first.chunk_id))
        self.assertEqual(restored.search(chat, [a.id], "summary"), [])
        restored.add(chat, "recovered.pdf", self.a)
        self.assertEqual(restored.resolve(chat, first.chunk_id).page_number, 2)
        self.assertEqual(self.encoder.call_count, 2)
        restored.remove(chat, a.id)
        self.assertIsNone(restored.resolve(chat, first.chunk_id))
        self.assertEqual(restored.resolve(chat, second.chunk_id).text, "Seoul")

    def test_concept_search_includes_other_selected_documents(self):
        chat, _ = self.h.add(None, "first.pdf", pdf(*["Lisbon"] * 8))
        self.h.add(chat, "second.pdf", self.b)
        ids = [d.id for d in self.h.load(chat).documents]
        chunks = self.h.search(chat, ids, "What is Lisbon?")
        self.assertEqual({c.document_id for c in chunks}, set(ids))
        selected = self.h.search(chat, ids[:1], "What is Lisbon?")
        self.assertEqual({c.document_id for c in selected}, {ids[0]})
