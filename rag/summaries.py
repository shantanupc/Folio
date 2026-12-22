"""Keep candidate summaries separate while retaining per-claim source labels."""

import re
from difflib import SequenceMatcher

from pydantic import BaseModel, Field

from rag.chunking import Chunk
from rag.citations import Generation, Statement
from rag.retrieval import is_overview


class ProfilePoint(BaseModel):
    text: str = Field(max_length=320)
    source: str


class Profile(BaseModel):
    background: ProfilePoint
    core_skills: ProfilePoint
    projects: list[ProfilePoint] = Field(max_length=3)

    def generation(self, context: dict[str, Chunk]) -> Generation:
        """Keep the qualification sentence and a short skills list even if the model runs on."""
        background = " ".join(self.background.text.split())
        background = re.split(r"(?<=[.!?])\s+(?=[A-Z])", background, maxsplit=1)[0]
        source = self.background.source
        # Prefer an explicit opening qualification over an inferred job title.
        for label, chunk in context.items():
            heading = re.search(r"(?im)^professional summary[: ]*\n", chunk.text)
            if heading:
                sentence = re.match(r".{10,300}?[.!?](?=\s|$)",
                                    " ".join(chunk.text[heading.end():].split()))
                if sentence:
                    background, source = sentence.group(), label
                    break
        skills = ", ".join(self.core_skills.text.split(", ")[:5])
        fields = [(background, source), (skills, self.core_skills.source)]
        fields.extend((p.text, p.source) for p in self.projects)
        return Generation(statements=[
            Statement(text=text, sources=[source]) for text, source in fields if text.strip()
        ])


def resume_sections(question: str, context: dict[str, Chunk]) -> list[tuple[str, dict[str, Chunk]]]:
    """Use a verified first-page heading only for résumé overviews, never for joint analysis."""
    if not is_overview(question) or re.search(
        r"compar|contrast|differ|similar|common|versus|\bvs\b|combined|consolidat|rank|together",
        question, re.I
    ):
        return []
    groups: dict[str, dict[str, Chunk]] = {}
    for key, chunk in context.items():
        groups.setdefault(chunk.document_id, {})[key] = chunk

    sections = []
    for group in groups.values():
        header = next((c for c in group.values() if c.page_number == 1 and c.start_offset == 0), None)
        if not header:
            return []
        name = header.text.strip().splitlines()[0].strip()
        text = "\n".join(c.text for c in group.values())
        parts = name.split()
        personal_name = 2 <= len(parts) <= 5 and all(
            re.fullmatch(r"[^\W\d_]+(?:[.'’-][^\W\d_]*)?", part) for part in parts
        )
        resume_terms = re.search(r"\b(skills|education|experience|projects)\b", text, re.I)
        if not (personal_name and "@" in header.text and resume_terms):
            return []
        sections.append((name, group))
    return sections


def summary_points(name: str, generation: Generation) -> list[Statement]:
    """Remove only redundant lead-ins and near-identical repetitions within one profile."""
    points = []
    seen = []
    lead = re.compile(r"^(?:" + re.escape(name) + r"|the candidate|the applicant|he|she|they)\s+"
                      r"(?:(?:has|have|is|are)\s+)?", re.I)
    for statement in generation.statements:
        text = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", statement.text.strip())
        text = lead.sub("", text.replace(f"**{name}**", name)).strip()
        text = re.sub(r"\s+[—–-]\s+GitHub$", "", text, flags=re.I)
        # A long skills list can end on the next section label.
        text = re.sub(r",\s*[^,]{1,40}:$", "", text)
        if text.strip("*: ").casefold() in {
            "", name.casefold(), "technical skills", "skills", "education", "projects",
            "professional summary", "summary", "experience", "work experience",
        }:
            continue
        words = re.findall(r"\w+", text.casefold())
        if any(words == old or (len(words) >= 5 and " ".join(words) in " ".join(old)) or (len(words) >= 10 and
               [w for w in words if w.isdigit()] == [w for w in old if w.isdigit()] and
               SequenceMatcher(None, words, old).ratio() >= 0.95) for old in seen):
            continue
        seen.append(words)
        points.append(Statement(text="- " + text[0].upper() + text[1:], sources=statement.sources))
    return points
