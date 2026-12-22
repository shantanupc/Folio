"""Broad summaries should cover the document without repeating definitions."""

import json
import unittest
from unittest.mock import Mock, patch

from rag.chunking import Chunk
from rag.citations import context_for
from rag.ollama import ask_llm
from rag.overview import Section, sections, wants_summary
from rag.retrieval import summary_order


class OverviewTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [Chunk(str(i), "book", "book.pdf", i, f"Chapter {i}", 0, 9, [])
                       for i in range(1, 15)]
        self.context = context_for(self.chunks)

    def test_page_coverage_despite_skewed_search_ranking(self):
        pages = {i: [i * 4 + j for j in range(4)] for i in range(14)}
        chosen = summary_order(pages, list(range(20)), 20)
        self.assertEqual(len(set(chosen)), 20)
        self.assertEqual({v // 4 for v in chosen}, set(pages))
        small = summary_order(pages, list(range(20)), 4)
        self.assertEqual((small[0], small[-1]), (0, 52))

    def test_summary_routing(self):
        self.assertTrue(wants_summary("Summarize the documents"))
        self.assertFalse(wants_summary("Compare both summaries"))
        self.assertFalse(wants_summary("Summarize in one sentence"))
        self.assertFalse(wants_summary("Explain planning"))

    def test_section_scope_and_repeat_removal(self):
        group = sections(self.context)[0]
        seen = []
        text = "The planner organizes activities required to achieve a goal."
        section = Section(heading="Planning", summary=text, sources=["SOURCE_1"])
        self.assertIn(text, section.point(group, seen).text)
        section.summary = text.replace("a goal", "the goal")
        self.assertIsNone(section.point(group, seen))
        section.sources = ["SOURCE_14"]
        with self.assertRaises(ValueError):
            section.point(group, seen)

    @patch("rag.ollama.requests.post")
    def test_citations_survive_section_assembly(self, post):
        responses = []
        for i in (1, 4, 7, 10, 14):
            response = Mock(status_code=200)
            response.json.return_value = {"response": json.dumps({
                "heading": f"Topic {i}", "summary": f"Example {i}.", "sources": [f"SOURCE_{i}"]
            })}
            responses.append(response)
        post.side_effect = responses
        result, refs = ask_llm("Summarize the PDF", self.context,
                               {c.chunk_id: c for c in self.chunks}.get)
        self.assertEqual(post.call_count, 5)
        self.assertEqual(refs["5"], "14")
        self.assertIn("Example 14. [5]", result.answer)
