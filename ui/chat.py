"""Welcome, conversation history and question handling."""

import logging
import re
from html import escape

import streamlit as st

from config import APP_NAME, CONTEXT_CHUNKS, LLM_MODEL
from history import Turn
from rag.pipeline import answer
from ui.agent_status import execution_summary, progress
from ui.brand import MARK
from ui.document import uploader
from ui.workspace import Workspace

PROMPTS = (
    ("Summarize the documents", "subject"),
    ("Explain the key concepts", "lightbulb"),
    ("Extract the most important facts", "bookmark"),
    ("Generate study questions", "quiz"),
)


def welcome(doc: bool) -> str | None:
    """Offer one clear next step based on document availability."""
    subtitle = ("Choose a starting point or ask your own question." if doc else
                "Upload PDFs to ask questions and explore the passages behind each answer.")
    st.html(f'<div class="welcome">{MARK}<h1>What would you like to discover?</h1>'
            f'<p>{subtitle}</p></div>')
    if not doc:
        with st.container(key="drop"):
            uploader("main")
        return None
    with st.container(key="prompts"):
        for i in range(0, len(PROMPTS), 2):
            for col, (prompt, icon) in zip(st.columns(2), PROMPTS[i:i + 2]):
                if col.button(prompt, icon=f":material/{icon}:", width="stretch"):
                    return prompt
    return None


def copy_button(answer: str, number: str, label: str = "Copy response") -> None:
    """Bind a clipboard action to escaped text without evaluating model output."""
    st.html(f"""<button class="copy" id="copy-{number}" data-answer="{escape(answer)}">
    <svg width="15" height="15" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="2">
    <rect x="8" y="8" width="13" height="13" rx="3"/><path d="M15 5V3H3V15H5"/></svg>
    {label}</button>
    <script>
    (() => {{
      const button = document.getElementById("copy-{number}");
      button.onclick = async () => {{
        const label = button.lastChild;
        try {{
          await navigator.clipboard.writeText(button.dataset.answer);
          label.textContent = "Copied";
        }} catch {{
          label.textContent = "Clipboard blocked";
        }}
        setTimeout(() => label.textContent = "{label}", 2000);
      }};
    }})();
    </script>""", unsafe_allow_javascript=True)


def bind_citations() -> None:
    """Delegate inline anchors to the matching native source button, even inside a closed expander."""
    st.html("""<script>
    if (!window.folioCitations) {
      window.folioCitations = true;
      document.addEventListener("click", event => {
        const link = event.target.closest('a[href*="#folio_source_"]');
        if (!link || !/^#folio_source_[0-9_]+$/.test(link.hash)) return;
        event.preventDefault();
        event.stopPropagation();
        document.querySelector('.st-key-' + link.hash.slice(1) + ' button')?.click();
      }, true);
    }
    </script>""", unsafe_allow_javascript=True)


def render_turn(turn: Turn, number: int, workspace: Workspace) -> None:
    """Derive all link targets and labels from this turn's saved chunk IDs."""
    prefix = f"folio_source_{workspace.revision}_{number}_"
    sources = {key: workspace.history.resolve(workspace.active.id, cid)
               for key, cid in turn.sources.items()}

    def link(match: re.Match) -> str:
        ref = match[1]
        return f"[\\[{ref}\\]](#{prefix}{ref})" if sources.get(ref) else match[0]

    with st.chat_message("user", avatar=":material/person:"):
        st.text(turn.question)
    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        st.html(f"<strong>{escape(APP_NAME)}</strong>")
        st.markdown(re.sub(r"\[(\d+)\]", link, turn.answer))
        execution_summary(turn.trace)
        copy_button(turn.answer, f"answer_{number}")
        with st.expander(f"Sources · {len(sources) + len(turn.legacy)}", icon=":material/library_books:"):
            if not sources and not turn.legacy:
                st.caption("No verified references were returned.")
            for excerpt in turn.legacy:
                st.caption("Earlier passage · Page information unavailable")
                st.text(excerpt)
            for ref, chunk in sources.items():
                with st.container(border=True):
                    if not chunk:
                        st.caption(f"[{ref}] Source removed or unavailable")
                        continue
                    suffix = f" · {chunk.document_id[:6]}" if sum(d.name == chunk.filename for d in workspace.active.documents) > 1 else ""
                    st.text(f"[{ref}]  {chunk.filename}{suffix}  ·  Page {chunk.page_number}")
                    st.text(chunk.text)
                    with st.container(horizontal=True, vertical_alignment="center"):
                        if st.button("View source", key=prefix + ref, icon=":material/open_in_new:"):
                            workspace.viewer = (chunk.document_id, chunk.chunk_id)
                        copy_button(chunk.text, prefix + ref, "Copy passage")


def retry_question(question: str, turns: list[Turn]) -> str:
    """Resolve a standalone retry without feeding earlier answers to the model."""
    retry = re.compile(r"\s*(?:please )?(?:try again|retry|regenerate)(?: please)?[.!?]*\s*", re.I)
    if retry.fullmatch(question):
        return next((t.question for t in reversed(turns) if not retry.fullmatch(t.question)), question)
    return question


def chat(workspace: Workspace) -> None:
    """Generate only on explicit submission, never on navigation or preview."""
    active = workspace.active
    docs = active.documents if active else []
    turns = active.turns if active else []
    if turns:
        bind_citations()
        if st.button("Clear conversation", icon=":material/delete_sweep:", type="tertiary"):
            workspace.clear()
            st.rerun()
    if len(workspace.scope) > CONTEXT_CHUNKS:
        st.warning(f"Only {CONTEXT_CHUNKS} passages fit per question. Narrow the selection for comparisons.")
    if docs and not workspace.scope:
        st.info("Select at least one available PDF in the library to ask a question.")
    model_name = st.session_state.get("active_model", LLM_MODEL)
    placeholder = "Ask about your documents…" if docs else "Upload PDFs to start chatting"
    if docs and not model_name:
        placeholder = "Connect Ollama and refresh models in Settings"
    question = st.chat_input(placeholder, disabled=not workspace.scope or not model_name,
                             key=f"chat_{workspace.revision}")
    if not turns and not question and (not docs or (workspace.scope and model_name)):
        question = welcome(bool(docs))
    for number, turn in enumerate(turns):
        render_turn(turn, number, workspace)
    if (turns and workspace.scope and model_name and st.session_state.rag_mode == "Agentic"
            and turns[-1].trace.get("Status") in {"Insufficient evidence", "Invalid output", "Model failure"}):
        if st.button("Retry last question", icon=":material/refresh:", key=f"retry_{active.id}_{len(turns)}",
                     help="Run Agentic RAG again with the selected PDFs and save a new answer."):
            question = turns[-1].question
    if not question or not question.strip() or not workspace.scope or not model_name:
        return
    request = retry_question(question, turns)
    with st.chat_message("user", avatar=":material/person:"):
        st.text(question)
    try:
        mode = st.session_state.rag_mode
        with st.status("Starting…", expanded=mode=="Agentic") as panel:
            options = {"model_name": model_name}
            if mode=="Agentic":
                options["cfg"] = st.session_state.agent_config
                if turns:
                    options["previous"] = retry_question(turns[-1].question,turns[:-1])
            turn = answer(workspace.history,active.id,workspace.scope,request,mode=mode,
                          emit=lambda event: progress(panel,event),**options)
            panel.update(label=turn.trace.get("Status","Completed"),expanded=False)
    except Exception as exc:
        logging.error("Question answering failed (%s)",type(exc).__name__)
        st.error("Couldn’t answer this question. Check the local models and Ollama connection.")
        return
    turn.question = question
    workspace.append(turn)
    st.rerun()
