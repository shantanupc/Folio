"""Workspace navigation and local model settings."""

import sqlite3

import streamlit as st

from config import EMBEDDING_MODEL, LLM_MODEL, OLLAMA_URL
from history import ChatInfo, History
from rag.ollama import list_models
from ui.agent_status import mode_settings
from ui.brand import brand
from ui.document import library_panel
from ui.workspace import Workspace


@st.dialog("Rename chat")
def rename_chat(workspace: Workspace, item: ChatInfo) -> None:
    """Edit only the display title, preserving the original filename."""
    with st.form(f"rename_{item.id}"):
        title = st.text_input("Chat name", item.title, max_chars=100, key=f"title_{item.id}")
        if st.form_submit_button("Save name", type="primary"):
            try:
                workspace.history.rename(item.id, title)
            except ValueError as exc:
                st.warning(str(exc))
            except sqlite3.Error:
                st.error("Could not save the new name. Check local storage and retry.")
            else:
                st.rerun()


@st.dialog("Delete chat?")
def delete_chat(workspace: Workspace, item: ChatInfo) -> None:
    """Require explicit confirmation before removing a saved PDF and its messages."""
    st.text(item.title)
    st.warning("This permanently deletes the chat, its messages and any PDFs unique to it.")
    if st.button("Delete permanently", type="primary"):
        try:
            workspace.delete(item.id)
        except sqlite3.Error:
            st.error("Could not delete this chat. Check local storage and retry.")
        else:
            st.rerun()
    if st.button("Cancel"):
        st.rerun()


def history_panel(workspace: Workspace, chats: list[ChatInfo]) -> None:
    """List saved conversations using IDs so duplicate names remain independent."""
    if not chats:
        st.caption("Upload a PDF to start your first saved chat.")
    for item in chats:
        active = workspace.active is not None and workspace.active.id == item.id
        with st.container(border=True):
            st.text(item.title)
            st.caption(f"{item.filename} · {item.count} Q&A")
            with st.container(horizontal=True, gap="small"):
                if st.button("Active" if active else "Open", key=f"open_{item.id}",
                             disabled=active, width="stretch"):
                    try:
                        workspace.restore(item.id)
                    except (LookupError, ValueError, RuntimeError):
                        st.error("Could not reopen this chat. Refresh history and try again.")
                    else:
                        st.rerun()
                if st.button("", icon=":material/edit:", key=f"rename_chat_{item.id}", help="Rename chat"):
                    rename_chat(workspace, item)
                if st.button("", icon=":material/delete:", key=f"delete_{item.id}", help="Delete chat"):
                    delete_chat(workspace, item)


def sidebar(workspace: Workspace, chats: list[ChatInfo]) -> None:
    """Render controls shared by empty and active sessions."""
    with st.sidebar:
        brand()
        st.button("New chat", icon=":material/add:", type="primary", width="stretch",
                  on_click=workspace.switch, disabled=workspace.active is None)
        mode_settings()
        current, history = st.tabs(["Library", "History"], key=f"panel_{workspace.revision}")
        with current:
            library_panel(workspace)
        with history:
            history_panel(workspace, chats)
        st.divider()
        st.html('<div class="label">Settings</div>')
        st.segmented_control("Theme", ["Auto", "Light", "Dark"], default="Auto",
                             key="appearance", required=True, width="stretch",
                             help="Auto follows your browser’s system color preference.")
        model_settings(workspace.history)


def remember_model(history: History) -> None:
    """Persist only explicit selections from this session's installed tags."""
    name = st.session_state.model_picker
    if name and name in (st.session_state.ollama_tags or []):
        st.session_state.preferred_model = name
        try:
            history.save_model(name)
        except sqlite3.Error:
            st.session_state.model_save_error = True


def model_settings(history: History) -> None:
    """Discover models on startup or refresh, without loading any model weights."""
    state = st.session_state
    if "preferred_model" not in state:
        state.preferred_model = history.preferred_model() or LLM_MODEL
    if "ollama_tags" not in state:
        state.ollama_tags = list_models()
        tags = state.ollama_tags or []
        preferred = state.preferred_model
        state.model_picker = preferred if preferred in tags else (
            LLM_MODEL if LLM_MODEL in tags else next(iter(tags), None)
        )

    models = state.ollama_tags
    status = "Unavailable" if models is None else "Connected" if models else "No models"
    color = "ready" if models else "warning"
    st.html(f'<div class="status">Ollama<span class="{color}">{status}</span></div>')
    state.active_model = st.selectbox(
        "Ollama model", models or [], key="model_picker", disabled=not models,
        on_change=remember_model, args=(history,),
        help="Used for new answers in both modes. Your selection is saved locally.",
    )
    if models is None:
        st.caption("Start Ollama, then refresh the list.")
    elif not models:
        st.caption("Install an Ollama model, then refresh the list.")
    elif state.preferred_model not in models:
        st.caption(f"Preferred model unavailable. Using {state.active_model}.")
    if state.pop("model_save_error", False):
        st.warning("Model changed for this session only. Check local storage.")
    st.button("Refresh models", icon=":material/refresh:", type="tertiary",
              on_click=state.pop, args=("ollama_tags", None))
    with st.expander("Model details", icon=":material/tune:"):
        st.caption("Embedding model")
        st.text(EMBEDDING_MODEL)
        st.caption("Ollama endpoint")
        st.text(OLLAMA_URL)
