"""One bounded graph per submission. No shared mutable conversation or model state."""

import json
import logging
import re

from langsmith import tracing_context

from agents import answers, recovery
from agents.evidence import evaluate, label, merge, prioritize
from agents.graph import build_graph
from agents.model import InvalidOutput, LocalModel, StopRun
from agents.planning import analyze, make_plan
from agents.runtime import LABELS, Runtime
from agents.state import AgentState, CheckedDraft
from agents.tools import DocumentTools
from config import AGENT_CONFIG, LLM_MODEL, AgentConfig
from history import History, Turn
from rag.citations import Generation, normalize_labels, validate

LOG = logging.getLogger(__name__)


def finish(status: str, answer: str) -> dict:
    return dict(route="final", status=status, answer=answer, refs={})


def insufficient(s: AgentState) -> dict:
    gaps = s.get("evaluation")
    topics = ", ".join(gaps.missing[:5]) if gaps else ""
    return finish(
        "Insufficient evidence",
        "I couldn't find enough support in the selected PDFs"
        + (" for " + safe(topics) if topics else "")
        + ".",
    )


def safe(text: str) -> str:
    return re.sub(r"[^\w .,()?—-]", " ", text)[:320]


class Workflow:
    def __init__(
        self,
        history: History,
        chat: int,
        scope: list[str],
        cfg: AgentConfig,
        previous: str,
        cancelled,
        model_factory,
        model_name: str,
    ):
        self.rt = Runtime(cfg, cancelled)
        self.cfg = cfg
        self.tools = DocumentTools(history, chat, scope, cfg)
        self.model = model_factory(self.rt) if model_factory else LocalModel(self.rt, model_name)
        self.model_name = model_name
        self.previous = previous
        self.labels = {}

    def guard(self, name):
        def node(s: AgentState):
            rt = self.rt
            start = len(rt.events)
            if name == "final" and rt.steps >= self.cfg.max_graph_steps:
                return {}
            if name == "final" and s.get("status") in ("Cancelled", "Timeout"):
                return {}
            try:
                rt.check()
                rt.steps += 1
                if rt.steps > self.cfg.max_graph_steps and name != "final":
                    raise StopRun(
                        "Step limit", "Workflow step limit reached. Try a more focused question."
                    )
                rt.event(LABELS[name], "Active")
                update = getattr(self, name)(s)
                rt.check()
                rt.event(LABELS[name])
            except Exception as exc:
                if isinstance(exc, StopRun):
                    update = finish(*exc.args)
                elif isinstance(exc, InvalidOutput) and s.get("previous_checked"):
                    rt.event(LABELS[name] + " · invalid revision", "Failed")
                    update = self.restore_checked(s)
                elif isinstance(exc, InvalidOutput):
                    update = finish(
                        "Invalid output",
                        "I couldn’t verify a structured answer. Try a more focused question.",
                    )
                else:
                    LOG.warning("Agent node %s failed (%s)", name, type(exc).__name__)
                    update = finish(
                        "Workflow failed",
                        "Couldn’t complete this step. Check your documents and local models.",
                    )
                if "status" in update:
                    rt.event(LABELS[name] + " · " + update["status"], "Failed")
            update.update(events=rt.events[start:], calls=rt.calls)
            return update

        return node

    def analyze(self, s: AgentState) -> dict:
        q = s["original"].strip()
        scope = s["scope"]
        if self.tools.empty:
            return finish("Empty library", "Upload a PDF to get started.")
        if not scope or set(scope) != set(self.tools.docs):
            return finish("Invalid selection", "Select available documents from this chat.")
        if len(q) > 4000:
            return finish("Question too long", "Please shorten the question to 4,000 characters.")
        a = analyze(q, scope, self.previous)
        if not a.retrieve:
            msg = (
                "Which topic or document would you like me to focus on?"
                if a.intent == "ambiguous"
                else "I can only search the selected PDFs. Ask about their contents."
            )
            return dict(analysis=a, **finish(a.intent.capitalize(), msg))
        if a.follow_up:
            q = f"{q} (Previous question: {self.previous[:600]})"[:4096]
        self.rt.event(f"{a.intent.capitalize()} · {len(scope)} selected")
        if a.complexity == "complex":
            return dict(question=q, analysis=a, route="plan")
        self.rt.event("Planning and model routing · direct lookup", "Skipped")
        tasks = self.tools.select(make_plan(q, a, self.cfg).tasks, a.intent)
        return dict(question=q, analysis=a, targets=tasks, pending=tasks, route="retrieve")

    def plan(self, s: AgentState) -> dict:
        p = make_plan(s["question"], s["analysis"], self.cfg)
        self.rt.event(f"{p.strategy.replace('_', ' ')} · {len(p.tasks)} queries")
        return dict(plan=p, pending=p.tasks, route="select")

    def select(self, s: AgentState) -> dict:
        intent = s["analysis"].intent
        overview = False
        if intent == "analytical" and not s["retries"] and len(s["pending"]) == 1:
            overview, method = self.model.overview(
                s["question"], self.tools.registry, self.cfg.native_tool_calling
            )
            self.rt.event(method)
        if s["replans"] and len(s["scope"]) > 1 and intent not in ("metadata", "summary"):
            # A failed collection search can hide hits in smaller files.
            intent = "comparison"
        calls = self.tools.select(s["pending"], intent, overview)
        return dict(pending=calls, targets=s.get("targets", calls), route="retrieve")

    def retrieve(self, s: AgentState) -> dict:
        rt, pool = self.rt, dict(s.get("evidence", {}))
        done, executed = [], []
        failures = 0
        for task in s["pending"]:
            rt.check()
            if task.after and not any(t.topic == task.after for t in s["completed"] + done):
                rt.event("Waiting for prerequisite", "Skipped")
                continue
            args = self.tools.arguments(task, s["retries"])
            key = task.tool + json.dumps(
                {k: " ".join(str(v).casefold().split()) for k, v in args.items() if k != "top_k"},
                sort_keys=True,
            )
            if key in s["executed"] or key in executed:
                rt.event("Duplicate lookup", "Skipped")
                continue
            executed.append(key)
            if task.tool.startswith("search_"):
                rt.queries.add(task.query)
            docs = [task.doc] if task.doc else list(self.tools.docs)
            names = ", ".join(self.tools.docs[d].name for d in docs)
            rt.event(f"{task.tool} · {names} · {task.query}", "Called")
            rt.operations += 1
            try:
                result = self.tools.registry[task.tool].invoke(args)
            except Exception as exc:
                LOG.warning("Tool %s failed (%s)", task.tool, type(exc).__name__)
                rt.event(task.tool, "Failed")
                failures += 1
                continue
            if task.tool == "get_chunk_content":
                docs = [hit.chunk.document_id for hit in result]
            rt.docs.update(docs)
            if s["analysis"].intent == "metadata":
                rows = result if isinstance(result, list) else [result]
                return finish(
                    "Completed",
                    "\n\n".join(
                        f"**{safe(d['name'])}** · {d['pages']} pages · {d['size']:,} bytes · {d['count']} chunks"
                        for d in rows
                    ),
                )
            rt.chunks.update(h.chunk.chunk_id for h in result)
            merge(
                pool,
                result,
                task,
                s["retries"],
                self.cfg.max_evidence_chunks,
                bool(task.page or task.chunk or s["analysis"].intent == "summary"),
            )
            rt.event(f"{task.tool} · {len(result)} passages")
            if result:
                done.append(task)
        return dict(
            evidence=pool, completed=done, executed=executed, failures=failures, route="evaluate"
        )

    def evaluate(self, s: AgentState) -> dict:
        pool = s["evidence"]
        ev = evaluate(pool, s["targets"])
        pool = {k: v for k, v in pool.items() if v.relevant}
        if ev.missing:
            self.rt.event("Missing support · " + safe(", ".join(ev.missing)))
        self.rt.event(
            f"{len(pool)} relevant passages · {len(ev.missing)} gaps · {len(ev.conflicts)} possible conflicts"
        )
        retry = s["retries"] < self.cfg.max_retrieval_retries and any(
            not (t.chunk or t.page) for t in s["targets"]
        )
        if retry and (ev.missing or (ev.conflicts and not s["retries"])):
            if self.cfg.enable_query_rewriting:
                if (not pool and not s.get("spelling") and s["analysis"].intent in ("concept", "factual")
                        and len(s["targets"]) == 1):
                    hint = recovery.spelling_hint(s["question"], s["evidence"])
                    if hint:
                        return dict(evidence=pool, evaluation=ev, spelling=hint, route="rewrite")
                return dict(evidence=pool, evaluation=ev, route="rewrite")
            if self.can_replan(s):
                return dict(evidence=pool, evaluation=ev, route="replan")
        if ev.missing and s["retries"] >= self.cfg.max_retrieval_retries:
            self.rt.event("Retrieval retry limit reached", "Stopped")
        if not pool:
            result = (
                finish(
                    "Tool failure",
                    "Could not read the requested passages. Check the document selection.",
                )
                if s["failures"]
                else insufficient(dict(s, evaluation=ev))
            )
        else:
            result = dict(route="generate")
        return dict(evidence=pool, evaluation=ev, **result)

    def can_replan(self, s):
        return self.cfg.enable_dynamic_replanning and s["replans"] < self.cfg.max_replanning_attempts

    def rewrite(self, s: AgentState) -> dict:
        n = s["retries"] + 1
        if s.get("spelling"):
            old, new = s["spelling"]
            corrected = re.sub(rf"\b{old}\b", new, s["question"], flags=re.I)
            if corrected != s["question"]:
                task = s["targets"][0].model_copy(update={"query": corrected, "topic": corrected})
                self.rt.event(f"Retrieval retry {n} · trying {new} for {old}")
                return dict(question=corrected, targets=[task], pending=[task], retries=n, route="select")
        pending = recovery.rewrite(s["targets"], s["evaluation"], n, self.cfg.max_sub_queries)
        if not pending:
            return dict(route="generate") if s["evidence"] else insufficient(s)
        self.rt.event(f"Retrieval retry {n} · {len(pending)} focused searches")
        change = self.can_replan(s) and (s["analysis"].complexity == "complex" or s["failures"] or n > 1)
        return dict(pending=pending, retries=n, route="replan" if change else "select")

    def replan(self, s: AgentState) -> dict:
        n = s["replans"] + 1
        candidates = [
            t
            for t in s["pending"]
            if not (t.page or t.chunk)
            and (not s["evaluation"].missing or label(t) in s["evaluation"].missing)
        ]
        pending = recovery.replan(candidates[: self.cfg.max_sub_queries], s["evaluation"], n)
        self.rt.event(
            f"Plan {n + 1} · revisiting gaps or conflicting facts · {len(s['completed'])} lookups retained"
        )
        if len(s["scope"]) > 1:
            self.rt.event("Check each affected document independently")
        plan = s.get("plan") or make_plan(s["question"], s["analysis"], self.cfg)
        return dict(
            plan=plan.model_copy(update={"tasks": plan.tasks + pending}),
            pending=pending,
            retries=s["retries"] + int(not self.cfg.enable_query_rewriting),
            replans=n,
            route="select",
        )

    def generate(self, s: AgentState) -> dict:
        selected = prioritize(s["evidence"], self.cfg.max_evidence_chunks, self.cfg.max_context_chars)
        if not selected:
            return insufficient(s)
        # Keep source labels stable even when a revision adds evidence.
        context = {}
        for cid, e in selected.items():
            if cid not in self.labels:
                self.labels[cid] = f"SOURCE_{len(self.labels) + 1}"
            context[self.labels[cid]] = e.chunk
        draft = answers.generate(self.model, s["question"], context, s.get("feedback", ""))
        cleaned = normalize_labels(draft, context)
        if cleaned != draft:
            self.rt.event("Removed duplicate source labels before verification")
        return dict(draft=cleaned, context=context, route="verify")

    def restore_checked(self, s: AgentState) -> dict:
        prior = s["previous_checked"]
        self.rt.event("Rechecking citations for the earlier supported claims")
        return dict(
            response=prior.response,
            context=prior.context,
            verification=prior.verification,
            route="validate",
        )

    def verify(self, s: AgentState) -> dict:
        draft, context = s["draft"], s["context"]
        semantic = self.cfg.enable_answer_verification
        if not semantic:
            self.rt.event("Semantic verification disabled", "Skipped")
        check = answers.verify(self.model, s["question"], draft, context, semantic)
        good = [c for i, c in enumerate(draft.statements, 1) if i not in check.unsupported]
        cited = {context[k].document_id for c in good for k in c.sources}
        if s["analysis"].intent in ("comparison", "summary"):
            check.missing.extend(d.name for d in self.tools.docs.values() if d.id not in cited)
        if s["analysis"].decompose:
            cited_ids = {context[k].chunk_id for c in good for k in c.sources}
            for task in s["targets"]:
                if not any(
                    (not task.doc or e.chunk.document_id == task.doc)
                    and any(o.relevant and o.topic == task.topic for o in e.origins)
                    for cid, e in s["evidence"].items()
                    if cid in cited_ids
                ):
                    check.missing.append(task.topic)
        if not draft.statements:
            check.missing.append(s["question"])
        self.rt.event(
            f"{len(good)} accepted · {len(check.unsupported)} rejected · {len(check.missing)} gaps"
        )
        result = (
            answers.render(Generation(statements=good), context, s["analysis"].intent == "comparison")
            if good
            else None
        )
        # If all requested documents are represented, omit rejected extras
        # instead of regenerating the entire comparison.
        if check.missing or not good or (check.unsupported and s["analysis"].intent != "comparison"):
            can_afford = self.rt.calls + 1 + int(semantic) <= self.cfg.max_llm_calls
            if s["revisions"] < self.cfg.max_answer_revisions and can_afford:
                revision = s["revisions"] + 1
                self.rt.event(f"Revision {revision} · check attribution and missing topics")
                more = (
                    check.missing
                    and not good
                    and s["retries"] < self.cfg.max_retrieval_retries
                    and self.cfg.enable_query_rewriting
                    and not any(t.page or t.chunk for t in s["targets"])
                )
                saved = CheckedDraft(result, context, check) if result else s.get("previous_checked")
                return dict(
                    previous_checked=saved,
                    verification=check,
                    revisions=revision,
                    route="rewrite" if more else "generate",
                    feedback="Recheck each fact and its source. Use exact words for names and numbers. Cover these gaps if supported: "
                    + safe(", ".join(check.missing)),
                )
            if not good:
                if s.get("previous_checked"):
                    return self.restore_checked(s)
                return dict(verification=check, **insufficient(s))
        return dict(verification=check, response=result, route="validate")

    def validate(self, s: AgentState) -> dict:
        result, ev = s["response"], s["evaluation"]

        def resolve(cid):
            c = self.tools.history.resolve(self.tools.chat, cid)
            return c if c and c.document_id in self.tools.docs else None

        try:
            refs = validate(result, s["context"], resolve)
        except ValueError:
            return finish(
                "Citation failure",
                "A source is invalid or unavailable. Please check the library and retry.",
            )
        if not refs:
            return insufficient(s)
        gaps = list(ev.missing) + s["verification"].missing
        for d in self.tools.docs.values():
            gaps = [g.replace(f"({d.id[:8]})", f"({d.name})") for g in gaps]
        if s["analysis"].decompose and self.cfg.enable_query_decomposition:
            gaps.extend(s["analysis"].required[self.cfg.max_sub_queries :])
        messages = []
        if gaps:
            messages.append(
                "I couldn't confirm full coverage of " + safe(", ".join(dict.fromkeys(gaps))) + "."
            )
        if ev.conflicts:
            messages.append(
                "The excerpts give different values for "
                + safe(", ".join(ev.conflicts))
                + ". Check the source conditions before drawing a conclusion."
            )
        if s["verification"].unsupported:
            messages.append("I omitted claims I couldn't verify.")
        if len(s["context"]) < len(s["evidence"]):
            messages.append("Only part of the retrieved evidence fit in this answer.")
        text = "\n\n".join([result.answer] + messages)
        if s.get("spelling"):
            old, new = s["spelling"]
            text = f"*Interpreted “{old}” as “{new}”.*\n\n{text}"
        return dict(answer=text, refs=refs, status="Partial" if messages else "Completed", route="final")

    def final(self, s: AgentState) -> dict:
        if not s["retries"]:
            self.rt.event("Retrieval retries", "Skipped")
        if not s["replans"]:
            self.rt.event("Replanning", "Skipped")
        return {}

    def run(self, question: str, scope: list[str], emit) -> Turn:
        graph = build_graph({name: self.guard(name) for name in LABELS})
        state = dict(original=question, scope=scope, retries=0, replans=0, revisions=0)
        with tracing_context(enabled=False):
            for kind, value in graph.stream(
                state,
                stream_mode=["values", "custom"],
                config={"recursion_limit": self.cfg.max_graph_steps + 3},
            ):
                if kind == "custom":
                    emit(value)
                else:
                    state = value
        return Turn(question, state["answer"], state.get("refs", {}), trace={"Model": self.model_name, **self.rt.summary(state)})


def run_agent(
    history: History,
    chat: int,
    scope: list[str],
    question: str,
    cfg: AgentConfig = AGENT_CONFIG,
    previous: str = "",
    emit=lambda event: None,
    cancelled=lambda: False,
    model_factory=None,
    model_name: str = LLM_MODEL,
) -> Turn:
    """Start with an empty evidence set, counters and tool registry for every question."""
    return Workflow(history, chat, scope, cfg, previous, cancelled, model_factory, model_name).run(
        question, scope, emit
    )
