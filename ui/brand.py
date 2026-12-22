"""Shared visual identity and theme."""

from base64 import b64encode
from html import escape
from pathlib import Path

import streamlit as st

from config import APP_NAME

SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" width="40" aria-hidden="true">
<rect width="48" height="48" rx="14" fill="#7054da"/>
<path fill="#baaaff" d="M10 15l18-6v24l-18 6z"/>
<path fill="white" d="M17 17l20-6v7l-13 4v4l10-3v6l-10 3v6l-7 2z"/></svg>"""


MARK = f'<img alt="" src="data:image/svg+xml;base64,{b64encode(SVG.encode()).decode()}">'


def apply_theme() -> None:
    """Resolve Auto in the browser, including live system preference changes."""
    mode = st.session_state.get("appearance", "Auto")
    media = {"Dark": "all", "Light": "not all"}.get(mode, "(prefers-color-scheme: dark)")
    css = Path(__file__).with_name("styles.css").read_text()
    st.html("<style>" + css.replace("THEME_QUERY", media) + "</style>")


def brand() -> None:
    """Render the sidebar wordmark."""
    st.html(f'<div class="brand">{MARK}{escape(APP_NAME)}</div>')
