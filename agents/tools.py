"""Read-only LangChain tools bound to a single chat and its authorized selection."""

from typing import Annotated

from langchain_core.tools import tool
from pydantic import Field

from agents.state import Hit, Task
from config import AgentConfig
from history import History
from rag.embeddings import encode
from rag.library import fetch_chunk
from rag.retrieval import scored_search, summary_order

Query = Annotated[str, Field(min_length=1, max_length=4096, pattern=r"\S")]
Limit = Annotated[int, Field(ge=1, le=40, strict=True)]
Page = Annotated[int, Field(ge=1, strict=True)]


class DocumentTools:
    def __init__(self, history: History, chat: int, scope: list[str], cfg: AgentConfig):
        self.history, self.chat, self.cfg = history, chat, cfg
        with history.connect() as db:
            docs = history.library.documents(db, chat)
        self.docs = {d.id: d for d in docs if d.id in scope}
        self.all_selected = len(docs) == len(self.docs)
        self.empty = not docs
        self.vectors = {}
        self.registry = {t.name: t for t in self._register()}

    def check(self, ids: list[str]) -> None:
        with self.history.connect() as db:
            current = {
                row[0] for row in db.execute("SELECT doc FROM membership WHERE chat=?", (self.chat,))
            }
        if (
            not set(ids) <= current
            or not ids
            or any(i not in self.docs or not self.history.library.available(i) for i in ids)
        ):
            raise ValueError("Document unavailable")

    def _read(self, ids: list[str], query="", k=0, page=0) -> list[Hit]:
        self.check(ids)
        if query and not query.strip():
            raise ValueError("A search requires a query")
        if query and query not in self.vectors:
            self.vectors[query] = encode([query])
        with self.history.connect() as db:
            allowed, pages = {}, {}
            for doc in ids:
                rows = db.execute(
                    """SELECT vector_id,id,page FROM chunks JOIN membership USING(doc)
                    WHERE chat=? AND doc=? AND (?=0 OR page=?) ORDER BY vector_id""",
                    (self.chat, doc, page, page),
                )
                for vector, cid, n in rows:
                    allowed[vector] = cid
                    pages.setdefault(n, []).append(vector)
            limit = self.cfg.max_evidence_chunks
            if query:
                ranked = scored_search(
                    self.history.library.store.get(db), self.vectors[query], allowed, min(k, limit)
                )
            else:
                ranked = [(v, None) for v in summary_order(pages, list(allowed), limit)]
            return [
                Hit(chunk, score)
                for v, score in ranked
                if (chunk := fetch_chunk(db, self.chat, allowed[v]))
            ]

    def _register(self):
        @tool
        def search_all_documents(query: Query, top_k: Limit) -> list[Hit]:
            """Search the entire chat when all documents are selected."""
            if not self.all_selected:
                raise ValueError("Restricted scope")
            return self._read(list(self.docs), query, top_k)

        @tool
        def search_selected_documents(query: Query, document_ids: list[str], top_k: Limit) -> list[Hit]:
            """Find relevant passages in the selected documents."""
            return self._read(document_ids, query, top_k)

        @tool
        def search_single_document(query: Query, document_id: str, top_k: Limit) -> list[Hit]:
            """Find specific facts or explanations within one document."""
            return self._read([document_id], query, top_k)

        @tool
        def get_document_metadata(document_id: str) -> dict:
            """Read the filename, page count, size and indexing information."""
            self.check([document_id])
            return vars(self.docs[document_id]).copy()

        @tool
        def list_available_documents() -> list[dict]:
            """List selected documents and their metadata."""
            self.check(list(self.docs))
            return [vars(d).copy() for d in self.docs.values()]

        @tool
        def get_page_content(document_id: str, page_number: Page) -> list[Hit]:
            """Read bounded indexed passages from one page, numbered from one."""
            return self._read([document_id], page=page_number)

        @tool
        def get_chunk_content(chunk_id: str) -> list[Hit]:
            """Resolve a known indexed passage identifier within the selection."""
            with self.history.connect() as db:
                c = fetch_chunk(db, self.chat, chunk_id)
            if not c or c.document_id not in self.docs:
                raise ValueError("Unavailable passage")
            self.check([c.document_id])
            return [Hit(c)]

        @tool
        def get_document_overview(document_id: str) -> list[Hit]:
            """Sample page openings for a broad document overview."""
            return self._read([document_id])

        return (
            search_all_documents,
            search_selected_documents,
            search_single_document,
            get_document_metadata,
            list_available_documents,
            get_page_content,
            get_chunk_content,
            get_document_overview,
        )

    def arguments(self, t: Task, attempt: int) -> dict:
        args = {"document_id": t.doc} if t.doc else {}
        if t.page and t.tool == "get_page_content":
            args["page_number"] = t.page
        if t.chunk and t.tool == "get_chunk_content":
            args["chunk_id"] = t.chunk
        if t.tool.startswith("search_"):
            args.update(query=t.query, top_k=min(40, self.cfg.initial_top_k + 2 * attempt))
            if t.tool == "search_selected_documents":
                args["document_ids"] = list(self.docs)
        return args

    def select(self, tasks: list[Task], intent: str, overview=False) -> list[Task]:
        """Expand independent per-document calls without widening the user's scope."""
        calls = []
        for t in tasks:
            docs = [t.doc] if t.doc else list(self.docs)
            if t.chunk and intent != "metadata":
                calls.append(t.model_copy(update={"tool": "get_chunk_content"}))
                continue
            if t.page and intent != "metadata":
                name = "get_page_content"
            elif intent == "metadata":
                name = "get_document_metadata" if len(docs) == 1 else "list_available_documents"
            elif overview or intent == "summary":
                name = "get_document_overview"
            elif len(docs) == 1 or intent == "comparison":
                name = "search_single_document"
            else:
                name = "search_all_documents" if self.all_selected else "search_selected_documents"
            for doc in (
                [""]
                if name
                in ("list_available_documents", "search_all_documents", "search_selected_documents")
                else docs
            ):
                calls.append(t.model_copy(update={"doc": doc, "tool": name}))
        return calls
