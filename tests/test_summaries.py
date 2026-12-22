"""Regression cases for multi-person summaries and retry requests."""

import json
import unittest
from unittest.mock import Mock, patch

from history import Turn
from rag.chunking import Chunk
from rag.citations import context_for
from rag.ollama import ask_llm
from rag.summaries import resume_sections
from ui.chat import retry_question


def resume(name, project, key):
    text = f"{name}\nhello@example.org\nSkills\nPython\nProjects\n{project}"
    return Chunk(key, key, "resume.pdf", 1, text, 0, len(text), [])


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [resume("Asha Shah", "Library app", "one"),
                       resume("Ravi Rao", "Resource monitor", "two")]
        self.context = context_for(self.chunks)

    @patch("rag.ollama.requests.post")
    def test_independent_sections_and_citations(self, post):
        responses = []
        for i, chunk in enumerate(self.chunks, 1):
            name = chunk.text.splitlines()[0]
            project = chunk.text.splitlines()[-1]
            source = f"SOURCE_{i}"
            point = {"text": f"{name} has built {project}.", "source": source}
            data = {"background": {"text": f"{name} is a graduate.", "source": source},
                    "core_skills": {"text": "Python", "source": source},
                    "projects": [point, point]}
            response = Mock(status_code=200)
            response.json.return_value = {"response": json.dumps(data)}
            responses.append(response)
        post.side_effect = responses
        result, refs = ask_llm("Summarize the documents", self.context,
                               {c.chunk_id: c for c in self.chunks}.get)
        self.assertEqual(refs, {"1": "one", "2": "two"})
        self.assertEqual(result.answer.count("Asha Shah"), 1)
        self.assertEqual(result.answer.count("Ravi Rao"), 1)
        self.assertEqual(result.answer.count("Built Library app. [1]"), 1)
        self.assertIn("Built Resource monitor. [2]", result.answer)
        self.assertNotIn("Ravi Rao", post.call_args_list[0].kwargs["json"]["prompt"])
        self.assertNotIn("Asha Shah", post.call_args_list[1].kwargs["json"]["prompt"])

    def test_joint_comparisons_and_direct_questions(self):
        for question in ("Compare the project summaries", "What is her name?"):
            self.assertFalse(resume_sections(question, self.context))

    def test_retry_resolves_previous_request(self):
        turns = [Turn("Summarize the documents", "old"), Turn("try again", "old")]
        self.assertEqual(retry_question("Try again!", turns), turns[0].question)
        self.assertEqual(retry_question("Compare them", turns), "Compare them")
