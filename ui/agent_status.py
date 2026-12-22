"""Render observable operations only. Completed turns read their saved traces."""

import streamlit as st

from config import AGENT_CONFIG, AgentConfig


def mode_settings() -> None:
    mode = st.segmented_control(
        "Processing mode",
        ["Traditional", "Agentic"],
        default="Traditional",
        key="rag_mode",
        required=True,
        width="stretch",
        help="Traditional uses direct search. Agentic can refine searches and check claims.",
    )
    if mode == "Agentic":
        with st.expander("Agent settings", icon=":material/tune:"):
            cfg = AGENT_CONFIG
            retries = st.slider("Retrieval retries", 0, 5, cfg.max_retrieval_retries)
            revisions = st.slider("Answer revisions", 0, 3, cfg.max_answer_revisions)
            k = st.slider("Passages per search", 1, 20, cfg.initial_top_k)
            check = st.toggle("Model verification", value=cfg.enable_answer_verification)
            st.session_state.agent_config = AgentConfig(
                **{
                    **cfg.model_dump(),
                    "max_retrieval_retries": retries,
                    "max_answer_revisions": revisions,
                    "initial_top_k": k,
                    "enable_answer_verification": check,
                }
            )


def progress(panel, event: dict) -> None:
    if event["status"] == "Active":
        panel.update(label=event["text"] + "…")
    else:
        panel.text(f"{event['status']} · {event['text']}")


def execution_summary(trace: dict) -> None:
    if trace:
        title = f"Agentic RAG · {trace['Status']} · {trace['Duration']}"
        with st.expander(title, icon=":material/route:"):
            st.text("\n".join(f"{k}   {v}" for k, v in trace.items() if k != "events"))
            st.divider()
            for event in trace["events"]:
                st.text(f"{event['status']} · {event['text']}")
