"""Sequential, bounded local inference. Model outputs never execute tools directly."""

import json
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError

from config import CONTEXT_TOKENS, LLM_MODEL, OLLAMA_THINK, OLLAMA_URL


class StopRun(Exception):
    """A safe public termination reason and status."""


class InvalidOutput(Exception):
    pass


class Choice(BaseModel):
    action: Literal["overview", "search"]


class LocalModel:
    def __init__(self, budget, model_name: str = LLM_MODEL):
        self.model_name = model_name
        self.budget = budget

    def invoke(self, system: str, prompt: str, schema=None, tools=None):
        timeout = self.budget.reserve()
        params = dict(
            model=self.model_name,
            base_url=OLLAMA_URL,
            temperature=0,
            reasoning=OLLAMA_THINK,
            num_ctx=CONTEXT_TOKENS,
            num_predict=1200,
            client_kwargs={"timeout": timeout, "trust_env": False},
        )
        if schema:
            params["format"] = schema
        model = ChatOllama(**params)
        if tools:
            model = model.bind_tools(tools)
        try:
            message = model.invoke([SystemMessage(content=system), HumanMessage(content=prompt)])
        except Exception as exc:
            self.budget.check()
            if "timeout" in type(exc).__name__.lower():
                raise StopRun("Timeout", "Ollama took too long to respond.") from exc
            raise StopRun(
                "Model failure", "Check the local Ollama connection and configured model."
            ) from exc
        self.budget.check()
        return message

    def structured(self, system: str, prompt: str, schema: type[BaseModel], shape=None):
        for fmt in (shape or schema.model_json_schema(), "json"):
            try:
                msg = self.invoke(system, prompt, fmt)
                return schema.model_validate_json(msg.content, strict=True)
            except (ValidationError, TypeError):
                prompt += "\nReturn only valid JSON matching " + json.dumps(schema.model_json_schema())
            except StopRun as exc:
                if exc.args[0] != "Model failure" or fmt == "json":
                    raise
                prompt += "\nReturn JSON matching " + json.dumps(schema.model_json_schema())
        raise InvalidOutput()

    def overview(self, q: str, registry: dict, native: bool) -> tuple[bool, str]:
        """Ask only for a strategy on open analytical questions. Discard model arguments."""
        if native:
            tools = [registry[k] for k in ("search_single_document", "get_document_overview")]
            try:
                calls = self.invoke(
                    "Choose one document tool for this analytical question. "
                    "Use document_id 'selected' and top_k 5.",
                    q,
                    tools=tools,
                ).tool_calls
                if len(calls) == 1 and calls[0]["name"] in {t.name for t in tools}:
                    return calls[0]["name"] == "get_document_overview", "Native tool choice"
            except StopRun as exc:
                if exc.args[0] != "Model failure":
                    raise
        try:
            choice = self.structured(
                "Choose overview for a broad assessment or search for specific details.", q, Choice
            )
            return choice.action == "overview", "Structured tool choice"
        except InvalidOutput:
            return False, "Default semantic search"
