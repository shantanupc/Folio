"""Batch upload lifecycle and compact document library."""

import logging

import streamlit as st

from rag.pdf import DocumentError
from ui.workspace import Workspace


def queue_upload(key: str) -> None:
    files = st.session_state[key]
    if files:
        st.session_state.pending = [(file.name, file.getvalue()) for file in files]
        st.session_state.upload_id += 1


def uploader(location: str) -> None:
    key = f"{location}_{st.session_state.library_workspace.revision}_{st.session_state.upload_id}"
    st.file_uploader("Upload PDFs", type="pdf", key=key, label_visibility="collapsed",
                     accept_multiple_files=True, on_change=queue_upload, args=(key,))


def process_upload(workspace: Workspace, files: list[tuple[str, bytes]]) -> None:
    """Each file gets an independent transaction, progress bar and outcome."""
    chat = workspace.active.id if workspace.active else None
    notices = []
    for name, data in files:
        st.text(name)
        bar = st.progress(1, "Checking for duplicates")
        try:
            chat, message = workspace.history.add(chat, name, data, bar.progress)
            bar.progress(100, message)
            notices.append(("warning" if "skipped" in message else "success", name, message))
        except DocumentError as exc:
            notices.append(("warning", name, str(exc)))
        except Exception:
            logging.exception("Could not index PDF")
            notices.append(("error", name, "Indexing failed. Check storage and the embedding model."))
    if chat:
        workspace.restore(chat)
    st.session_state.notices = notices
    st.rerun()


@st.dialog("Remove documents?")
def confirm_remove(workspace: Workspace, doc_id: str | None) -> None:
    label = "this PDF" if doc_id else "all PDFs in this chat"
    st.write(f"Remove {label}? Messages will remain, but removed sources will be unavailable.")
    if st.button("Remove permanently", type="primary"):
        workspace.remove(doc_id)
        st.rerun()
    if st.button("Cancel"):
        st.rerun()


def library_panel(workspace: Workspace) -> None:
    docs = workspace.active.documents if workspace.active else []
    with st.container(key="upload"):
        uploader("side")
    if not docs:
        return
    rev = workspace.revision
    mode_key = f"mode_{rev}"
    keys = {d.id: f"pick_{rev}_{d.id}" for d in docs}

    def select_all(value: bool) -> None:
        for key in keys.values():
            st.session_state[key] = value
        st.session_state[mode_key] = "Selected documents"

    def selected() -> None:
        st.session_state[mode_key] = "Selected documents"

    labels = {d.id: d.name + (f" · {d.id[:6]}" if sum(x.name == d.name for x in docs) > 1 else "")
              for d in docs}
    ready = [d for d in docs if workspace.history.library.available(d.id)]
    st.caption(f"{len(docs)} PDFs · {sum(d.count for d in docs)} chunks · "
               + ("Indexed" if len(ready) == len(docs) and all(not d.skipped for d in docs) else "Partial"))
    mode = st.selectbox("Search", ["All documents", "Selected documents", "Single document"],
                        key=mode_key)
    if mode == "Single document":
        single = st.selectbox("Document", list(labels), format_func=labels.get, key=f"single_{rev}")
    with st.container(horizontal=True, gap="small", horizontal_alignment="center"):
        st.button("Select all", width="stretch", on_click=select_all, args=(True,))
        st.button("Deselect all", width="stretch", on_click=select_all, args=(False,))
    with st.container(height=340 if len(docs) > 2 else "content", border=False):
        for doc in docs:
            with st.container(border=True):
                st.session_state.setdefault(keys[doc.id], True)
                st.checkbox(labels[doc.id], key=keys[doc.id], on_change=selected)
                status = doc.status if doc in ready else "Missing PDF"
                st.caption(f"{doc.size / 1024:,.1f} KB · {doc.pages} pp · {doc.count} chunks · {status}")
                if doc.skipped:
                    st.caption("No text on pages " + doc.skipped)
                with st.container(horizontal=True):
                    if st.button("Preview", icon=":material/visibility:", key=f"view_{doc.id}",
                                 disabled=doc not in ready):
                        workspace.viewer = (doc.id, None)
                    if st.button("", icon=":material/delete:", key=f"remove_{doc.id}", help="Remove PDF"):
                        confirm_remove(workspace, doc.id)
    if st.button("Clear collection", type="tertiary", icon=":material/delete_sweep:"):
        confirm_remove(workspace, None)
    workspace.scope = [d.id for d in ready if mode == "All documents"
                       or mode == "Selected documents" and st.session_state[keys[d.id]]
                       or mode == "Single document" and d.id == single]
