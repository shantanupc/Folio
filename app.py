"""Streamlit entry point. Original application by Piyush Manohar Khairnar, 23/10/2026."""

import logging
import sqlite3
from html import escape

import streamlit as st

from config import APP_NAME, HISTORY_PATH, ICON
from history import History
from ui.brand import apply_theme
from ui.chat import chat
from ui.document import process_upload
from ui.sidebar import sidebar
from ui.workspace import Workspace
from ui.viewer import viewer


def get_workspace() -> Workspace:
    """Reuse the in-memory index while the database preserves chats across runs."""
    if "library_workspace" not in st.session_state:
        st.session_state.library_workspace = Workspace(History(HISTORY_PATH))
    return st.session_state.library_workspace


def main() -> None:
    """Initialize local history and route document and chat interactions."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    st.set_page_config(page_title=APP_NAME, page_icon=ICON, layout="wide")
    st.session_state.setdefault("upload_id", 0)
    apply_theme()
    try:
        workspace = get_workspace()
        chats = workspace.history.list_chats()
        active = next((c for c in chats if workspace.active and c.id == workspace.active.id), None)
        if workspace.active and not active:
            workspace.switch()
        sidebar(workspace, chats)
        title = escape(active.title) if active else "Document chat"
        st.html(f'<div class="bar">{title}<span>Local workspace</span></div>')
        pending = st.session_state.pop("pending", None)
        if pending:
            process_upload(workspace, pending)
        for level, name, message in st.session_state.pop("notices", []):
            getattr(st, level)(f"{name} · {message}")
        chat(workspace)
        if workspace.viewer:
            viewer(workspace)
        if workspace.history.library.store.notice:
            st.toast(workspace.history.library.store.notice)
            workspace.history.library.store.notice = ""
    except (OSError, sqlite3.Error):
        logging.exception("Local history unavailable")
        st.error("Could not read or save chat history. Check disk space and folder permissions.")


if __name__ == "__main__":
    main()
