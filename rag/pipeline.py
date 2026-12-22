"""Shared question-to-turn boundary for interactive use and offline comparisons."""

from collections.abc import Callable

from config import AGENT_CONFIG, LLM_MODEL, AgentConfig
from history import History, Turn
from rag.citations import context_for
from rag.ollama import ask_llm


def answer(
    history: History,
    chat: int,
    scope: list[str],
    question: str,
    *,
    mode: str = "Traditional",
    model_name: str = LLM_MODEL,
    cfg: AgentConfig = AGENT_CONFIG,
    previous: str = "",
    emit: Callable[[dict], None] = lambda event: None,
) -> Turn:
    if mode == "Agentic":
        from agents.workflow import run_agent

        return run_agent(history, chat, scope, question, cfg, previous, emit, model_name=model_name)
    if mode != "Traditional":
        raise ValueError("Unknown processing mode")
    emit({"status": "Active", "text": "Finding relevant passages"})
    chunks = history.search(chat, scope, question)
    if not chunks:
        return Turn(question, "No searchable passages found in the selected documents.")
    emit({"status": "Active", "text": "Generating a sourced answer"})
    result, refs = ask_llm(question, context_for(chunks), lambda cid: history.resolve(chat, cid),
                           model_name=model_name)
    return Turn(question, result.answer, refs)
