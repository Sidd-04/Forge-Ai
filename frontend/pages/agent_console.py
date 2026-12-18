from __future__ import annotations

import streamlit as st

from backend.app.modules.orchestrator import load_agent_runtime
from backend.app.services.database import get_db


def render_agent_console() -> None:
    db = get_db()
    agents = db.list_agents()

    hc1, hc2 = st.columns([2.5, 1.5], vertical_alignment="center")
    with hc1:
        st.markdown(
            """
            <h1 style="margin-bottom:0.2rem;">Agent Console</h1>
            <p style="color:#94A3B8;font-size:0.9rem;margin:0;">
              Interact with your generated intelligence.
            </p>
            """,
            unsafe_allow_html=True,
        )

    if not agents:
        st.info("No generated agents available yet. Build one in **Agent Studio**.")
        return

    agent_ids = [a["agent_id"] for a in agents]
    default_id = st.session_state.get("selected_agent_id")
    if default_id not in agent_ids:
        default_id = agent_ids[0]

    with hc2:
        selected_id = st.selectbox(
            "Select Agent",
            options=agent_ids,
            index=agent_ids.index(default_id),
            format_func=lambda aid: next(
                (f"{a['agent_name']} ({a['category']})" for a in agents if a["agent_id"] == aid), aid
            ),
            label_visibility="collapsed",
        )
        st.session_state["selected_agent_id"] = selected_id

    chat_col, ev_col = st.columns([2.1, 1.0], gap="large")

    with chat_col:
        history = db.get_chat_history(selected_id)
        if not history:
            st.info("Ask a question grounded in this agent's knowledge documents. Out-of-scope questions trigger an evidence-based refusal.")
        else:
            for msg in history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    if msg.get("tool_calls"):
                        tools_str = " ".join(
                            f"<span class='badge badge-blue'>Tool: {tc['tool_name']}</span>"
                            for tc in msg["tool_calls"]
                        )
                        st.markdown(tools_str, unsafe_allow_html=True)
                    if msg.get("citations"):
                        cits_str = " ".join(
                            f"<span class='badge badge-cyan'>{c['filename']} ({c['score']})</span>"
                            for c in msg["citations"]
                        )
                        st.markdown(cits_str, unsafe_allow_html=True)

        prompt = st.chat_input("Ask the generated agent a question...")
        if prompt:
            with st.chat_message("user"):
                st.markdown(prompt)
            try:
                with st.spinner("Retrieving context & generating grounded response..."):
                    runtime = load_agent_runtime(selected_id)
                    hist_payload = [{"role": m["role"], "content": m["content"]} for m in history]
                    result = runtime.run(prompt, history=hist_payload)
                db.add_chat_message(selected_id, "user", prompt)
                db.add_chat_message(
                    selected_id,
                    "assistant",
                    result["response"],
                    citations=result["citations"],
                    tool_calls=result["tool_calls"],
                )
                st.session_state["console_last_sources"] = result.get("retrieved_sources", [])
                st.rerun()
            except Exception as exc:
                st.error(f"Agent execution error: {exc}")

    with ev_col:
        st.markdown("### Retrieved Evidence")
        sources = st.session_state.get("console_last_sources", [])
        if sources:
            for s in sources:
                st.markdown(
                    f"""
                    <div class="glass-card" style="padding:0.8rem 1rem;margin-bottom:0.5rem;">
                      <div style="display:flex;justify-content:space-between;font-size:0.75rem;color:#22D3EE;" class="mono">
                        <span>{s['filename']}</span>
                        <span>{s['score']}</span>
                      </div>
                      <p style="font-size:0.78rem;color:#94A3B8;margin:0.35rem 0 0 0;">{s['text']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Retrieved document chunks for each turn will appear here for full transparency.")
