"""Regression tests for focused answers from multiple PDFs."""

import json
import unittest
from unittest.mock import Mock, patch

from rag.chunking import Chunk
from rag.citations import clean_text, context_for, same_claim
from rag.explanations import wants_explanation
from rag.ollama import ask_llm


class ExplanationTests(unittest.TestCase):
    def test_routing(self):
        for q in ("What is CNN?", "Define a neural network", "How does convolution work?"):
            self.assertTrue(wants_explanation(q))
        for q in ("What is the name?", "What is the difference between X and Y?",
                  "What is CNN in one sentence?", "Summarize this PDF"):
            self.assertFalse(wants_explanation(q))

    def test_duplicate_claims_keep_distinct_facts(self):
        self.assertTrue(same_claim("A CNN learns image features.", "CNN learns image features"))
        self.assertTrue(same_claim("Saving training time and resources.",
                                   "Saves training time and resources."))
        self.assertFalse(same_claim("Uses 32 filters.", "Uses 64 filters."))
        self.assertFalse(same_claim("Uses 1.5 units.", "Uses 1, 5 units."))
        self.assertFalse(same_claim("Weights are shared.", "Weights are not shared."))

    def test_footer_removal(self):
        text = "Filters identify edges.\nAuthor - 1234567890 ©Example Page 1"
        self.assertEqual(clean_text(text), "Filters identify edges.")
        self.assertEqual(clean_text("Read page 1 for context."), "Read page 1 for context.")

    @patch("rag.ollama.requests.post")
    def test_merged_definition_and_example(self, post):
        definition = "A convolutional neural network learns visual patterns."
        example = "A filter can detect an edge."
        chunks = [Chunk("a", "first", "a.pdf", 1, definition, 0, len(definition), []),
                  Chunk("b", "second", "b.pdf", 2, example + "\nName ©Example Page 2", 0, 50, [])]
        data = {"definition": {"text": definition, "source": "SOURCE_1"},
                "mechanism": {"text": definition[2:] + " Filters scan local regions.",
                              "source": "SOURCE_1"},
                "example": {"text": example, "source": "SOURCE_2"}}
        post.return_value = Mock(status_code=200)
        post.return_value.json.return_value = {"response": json.dumps(data)}
        response, refs = ask_llm("What is CNN?", context_for(chunks),
                                 {c.chunk_id: c for c in chunks}.get)
        self.assertNotIn("©Example", post.call_args.kwargs["json"]["prompt"])
        self.assertEqual(response.answer.count("learns visual patterns"), 1)
        self.assertIn("**How it works**", response.answer)
        self.assertIn("**Example**", response.answer)
        self.assertEqual(refs, {"1": "a", "2": "b"})
