"""One-page PDF preview, with a rendered image fallback."""

import streamlit as st
from streamlit_pdf_viewer import pdf_viewer

from rag.pdf import render_page
from ui.workspace import Workspace


def dismiss() -> None:
    st.session_state.library_workspace.viewer = None


@st.dialog("Document preview", width="large", on_dismiss=dismiss)
def viewer(workspace: Workspace) -> None:
    """A dialog fragment keeps page navigation independent of chat generation."""
    digest, chunk_id = workspace.viewer
    doc = next((d for d in workspace.active.documents if d.id == digest), None)
    chunk = workspace.history.resolve(workspace.active.id, chunk_id) if chunk_id else None
    if not doc or (chunk_id and (not chunk or chunk.document_id != digest)):
        st.warning("This source is no longer available.")
        return
    token = f"{workspace.revision}_{digest}_{chunk_id}"
    st.text(doc.name)
    a, b, c = st.columns([1, 1, 1])
    number = a.number_input(f"Page of {doc.pages}", 1, doc.pages, chunk.page_number if chunk else 1,
                            key=f"page_{token}")
    raster = c.checkbox("Image fallback", key=f"image_{token}")
    zoom = b.selectbox("Zoom", ["Fit", "100%", "125%", "150%", "200%"],
                       key=f"zoom_{token}", disabled=raster)
    try:
        data = workspace.history.library.read(digest)
        rendered, highlighted = render_page(data, number, chunk, raster)
    except Exception:
        st.error("Page unavailable. Re-upload the original PDF to restore missing or damaged files.")
        return
    if chunk:
        st.caption(f"Source · Page {chunk.page_number}" + (" · Highlighted" if highlighted else ""))
        st.text(chunk.text)
    if raster:
        st.image(rendered, width="stretch")
    else:
        pdf_viewer(rendered, height=480, zoom_level="auto" if zoom == "Fit" else int(zoom[:-1]) / 100,
                   key=f"pdf_{token}_{number}_{zoom}")
    with st.expander("Extracted text"):
        with workspace.history.connect() as db:
            row = db.execute("SELECT body FROM pages WHERE doc=? AND number=?", (digest, number)).fetchone()
        st.text(row[0] if row and row[0] else "No readable text on this page.")
    st.download_button("Download PDF", data, doc.name, "application/pdf", on_click="ignore")
