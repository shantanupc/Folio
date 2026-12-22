"""Offline PDF, retrieval, structured generation and source validation checks."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import faiss
import numpy as np
import pymupdf as fitz
import requests

from config import LLM_MODEL, OLLAMA_THINK
from rag.chunking import split_page
from rag.citations import Citation, Generation, Response, Statement, assemble, context_for, validate
from rag.ollama import ask_llm, list_models
from rag.pdf import DocumentError, extract_pages, render_page
from rag.retrieval import search


class PipelineTests(unittest.TestCase):
    def setUp(self):
        with fitz.open() as pdf:
            pdf.new_page().insert_text((24, 60), "Introduction. First example. Second example.")
            pdf.new_page().insert_text((24, 60), "The conference takes place in Lisbon.")
            self.data = pdf.tobytes()
        self.pages = extract_pages(self.data)
        self.chunks = [split_page(p, "doc", "study.pdf")[0] for p in self.pages]
        self.context = context_for(self.chunks)

    def resolve(self, cid):
        return next((c for c in self.chunks if c.chunk_id == cid), None)

    def test_scanned_page(self):
        with fitz.open() as pdf:
            page = pdf.new_page()
            page.insert_image(page.rect, stream=render_page(self.data, 1, raster=True)[0])
            with self.assertRaisesRegex(DocumentError, "No readable text"):
                extract_pages(pdf.tobytes())

    def test_page_windows_and_offsets(self):
        page = self.pages[0]
        chunks = split_page(page, "doc", "study.pdf", 26, 8)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))
        for chunk in chunks:
            self.assertEqual(chunk.page_number, 1)
            self.assertEqual(chunk.text, page.text[chunk.start_offset:chunk.end_offset])
            self.assertTrue(chunk.bounding_boxes)
            self.assertLessEqual(len(chunk.text), 26)
        with self.assertRaises(ValueError):
            split_page(page, "doc", "a", 2, 2)

    def test_preview_and_verified_highlighting(self):
        chunk = self.chunks[1]
        data, highlighted = render_page(self.data, 2, chunk)
        self.assertTrue(highlighted)
        with fitz.open(stream=data) as pdf:
            self.assertIn("Lisbon", pdf[0].get_text())
            self.assertTrue(pdf[0].get_drawings())
        self.assertFalse(render_page(self.data, 1, chunk)[1])
        self.assertFalse(render_page(self.data, 2, replace(chunk, text="changed"))[1])
        self.assertFalse(render_page(self.data, 2, replace(chunk, bounding_boxes=[]))[1])
        with self.assertRaises(DocumentError):
            render_page(self.data, 3)

    def test_filtered_search_before_top_k(self):
        index = faiss.IndexIDMap2(faiss.IndexFlatL2(2))
        vectors = np.zeros((100, 2), dtype="f")
        vectors[-1] = 100
        ids = np.arange(10, 110, dtype=np.int64)
        self.assertEqual(search(index, vectors[:1], {1: "id"}, 9), [])
        index.add_with_ids(vectors, ids)
        self.assertEqual(search(index, vectors[:1], {109: "id"}, 9), [109])
        self.assertEqual(search(index, vectors[:1], {200: "missing"}, 1), [])

    def test_repeated_statements_merge_evidence(self):
        result = assemble(Generation(statements=[
            Statement(text="One point.", sources=["SOURCE_1"]),
            Statement(text="One point.", sources=["SOURCE_1", "SOURCE_2"])
        ]))
        self.assertEqual(result.answer, "One point. [1] [2]")
        self.assertEqual(len(validate(result, self.context, self.resolve)), 2)

    def test_citation_validation(self):
        gen = Generation(statements=[Statement(text="A point.", sources=["SOURCE_2"] * 2),
                                     Statement(text="Another.", sources=["SOURCE_1", "SOURCE_2"])])
        result = assemble(gen)
        self.assertEqual(result.answer, "A point. [1]\n\nAnother. [2] [1]")
        self.assertEqual(validate(result, self.context, self.resolve)["1"], self.chunks[1].chunk_id)
        for bad in [Response(answer="test [9]", citations=result.citations),
                    Response(answer="test [1]", citations=[Citation(reference=1, source_id="SOURCE_8")]),
                    Response(answer="test [1]", citations=[Citation(reference=1, source_id="SOURCE_1"),
                                                          Citation(reference=1, source_id="SOURCE_2")])]:
            with self.assertRaises(ValueError):
                validate(bad, self.context, self.resolve)
        with self.assertRaises(ValueError):
            validate(result, self.context, lambda _: None)
        with self.assertRaises(ValueError):
            validate(result, self.context, lambda cid: replace(self.resolve(cid), page_number=42))

    @patch("rag.ollama.requests.post")
    def test_generation(self, post):
        post.return_value.json.return_value = {"response": Generation(statements=[
            Statement(text=self.chunks[1].text, sources=["SOURCE_1"])]).model_dump_json()}
        result, refs = ask_llm("Where?", self.context, self.resolve)
        self.assertEqual(refs["1"], self.chunks[1].chunk_id)
        self.assertIn("Lisbon", result.answer)
        body = post.call_args.kwargs["json"]
        self.assertEqual(body["model"], LLM_MODEL)
        self.assertEqual(body.get("think"), OLLAMA_THINK)
        self.assertIn("SOURCE_2", body["prompt"])
        self.assertIn("Where?", body["prompt"])
        self.assertFalse(body["stream"])

    @patch("rag.ollama.requests.post")
    def test_bounded_retry(self, post):
        post.return_value.json.return_value = {"response": "bad JSON"}
        self.assertFalse(ask_llm("Where?", self.context, self.resolve)[1])
        self.assertEqual(post.call_count, 2)
        post.side_effect = requests.ConnectionError()
        with self.assertRaises(requests.ConnectionError):
            ask_llm("Where?", self.context, self.resolve)

    @patch("rag.ollama.requests.get")
    def test_connection_status(self, get):
        get.return_value.json.return_value = {"models": []}
        self.assertEqual(list_models(), [])
        get.side_effect = requests.ConnectionError()
        self.assertIsNone(list_models())

    @patch("rag.ollama.requests.get")
    def test_installed_model_discovery(self, get):
        get.return_value.json.return_value = {"models": [
            {"name": "z:latest"}, {"model": "a:4b"}, {"name": "a:4b"}, {}, None,
        ]}
        self.assertEqual(list_models(), ["a:4b", "z:latest"])
        get.return_value.json.return_value = {"models": "invalid"}
        self.assertIsNone(list_models())
