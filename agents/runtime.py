"""Per-request execution counters and safe operational events."""

from time import monotonic

from langgraph.config import get_stream_writer

from agents.model import StopRun
from config import AgentConfig

LABELS = dict(
    analyze="Analyzing your question",
    plan="Planning searches",
    select="Choosing document tools",
    retrieve="Retrieving evidence",
    evaluate="Checking coverage",
    rewrite="Refining search queries",
    replan="Updating the plan",
    generate="Drafting an answer",
    verify="Checking claim support",
    validate="Validating citations",
    final="Preparing the response",
)


class Runtime:
    def __init__(self, cfg: AgentConfig, cancelled):
        self.start = monotonic()
        self.cfg = cfg
        self.cancelled = cancelled
        self.calls = self.steps = self.operations = 0
        self.docs, self.chunks, self.queries = set(), set(), set()
        self.events = []

    def check(self) -> float:
        if self.cancelled():
            raise StopRun("Cancelled", "Processing stopped.")
        left = self.cfg.max_execution_seconds - (monotonic() - self.start)
        if left <= 0:
            raise StopRun("Timeout", "Execution time limit reached. Try a narrower question.")
        return left

    def reserve(self) -> float:
        left = self.check()
        if self.calls >= self.cfg.max_llm_calls:
            raise StopRun("Call limit", "Local model call limit reached.")
        self.calls += 1
        return min(self.cfg.request_timeout, left)

    def event(self, text: str, status="Completed"):
        item = {"status": status, "text": text}
        self.events.append(item)
        get_stream_writer()(item)

    def summary(self, state: dict) -> dict:
        return {
            "Mode": "Agentic RAG",
            "Category": state["analysis"].intent if "analysis" in state else "Unknown",
            "Sub-queries": len(self.queries),
            "Tool operations": self.operations,
            "Documents searched": len(self.docs),
            "Unique chunks": len(self.chunks),
            "Retries": state.get("retries", 0),
            "Replans": state.get("replans", 0),
            "Revisions": state.get("revisions", 0),
            "Model calls": self.calls,
            "Validated citations": len(state.get("refs", {})),
            "Duration": f"{monotonic() - self.start:.2f} s",
            "Status": state["status"],
            "events": [e for e in self.events if e["status"] != "Active"],
        }
