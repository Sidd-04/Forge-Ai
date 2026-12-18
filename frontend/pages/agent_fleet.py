from __future__ import annotations

import json
from pathlib import Path
import streamlit as st

from backend.app.services.database import get_db
from frontend.backend_bridge import read_json_if_exists
from frontend.components import navigate_to


def render_agent_fleet() -> None:
    db = get_db()
    agents = db.list_agents()

    hc1, hc2 = st.columns([3, 1], vertical_alignment="center")
    with hc1:
        st.markdown(
            """
            <h1 style="margin-bottom:0.2rem;">Agent Fleet</h1>
            <p style="color:#94A3B8;font-size:0.9rem;margin:0;">
              Production-ready autonomous agents built and verified by ForgeAI.
            </p>
            """,
            unsafe_allow_html=True,
        )
    with hc2:
        if st.button("+ Forge New Agent", type="primary", use_container_width=True):
            navigate_to("Agent Studio")

    if not agents:
        st.info("No agents in fleet yet. Create your first agent in **Agent Studio**.")
        return

    cols = st.columns(3)
    for idx, ag in enumerate(agents):
        with cols[idx % 3]:
            srcs = " ".join(
                f"<span class='badge badge-muted'>{s}</span>" for s in ag.get("knowledge_sources", [])
            )
            st.markdown(
                f"""
                <div class="glass-card">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
                    <span class="badge badge-blue">{ag['category']}</span>
                    <span class="badge badge-cyan">{round(ag['evaluation_score']*100)}%</span>
                  </div>
                  <h3 style="margin:0 0 0.4rem 0;font-size:1.1rem;">{ag['agent_name']}</h3>
                  <p style="color:#94A3B8;font-size:0.8rem;min-height:48px;margin:0 0 0.65rem 0;">
                    {ag['description'][:160]}
                  </p>
                  <div style="display:flex;flex-wrap:wrap;gap:0.25rem;margin-bottom:0.75rem;">{srcs}</div>
                  <div class="mono" style="font-size:0.7rem;color:#94A3B8;">
                    Status: {ag['status'].upper()} · {ag['created_at'].split('T')[0]}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            b1, b2 = st.columns(2)
            with b1:
                if st.button("Open Chat", key=f"flt_chat_{ag['agent_id']}", type="primary", use_container_width=True):
                    navigate_to("Agent Console", selected_agent_id=ag["agent_id"])
                if st.button("Evaluations", key=f"flt_eval_{ag['agent_id']}", use_container_width=True):
                    navigate_to("DeepScan Lab", selected_run_id=ag["run_id"])

            def_data = read_json_if_exists(Path(ag["definition_path"]))
            with b2:
                if st.button("View Config", key=f"flt_cfg_{ag['agent_id']}", use_container_width=True):
                    st.session_state["fleet_inspect_agent"] = ag["agent_id"]
                if def_data:
                    st.download_button(
                        "Download JSON",
                        data=json.dumps(def_data, indent=2),
                        file_name=f"{ag['agent_id']}_definition.json",
                        mime="application/json",
                        key=f"flt_dl_{ag['agent_id']}",
                        use_container_width=True,
                    )

    inspect_id = st.session_state.get("fleet_inspect_agent")
    if inspect_id:
        ag = db.get_agent(inspect_id)
        if ag:
            def_data = read_json_if_exists(Path(ag["definition_path"]))
            with st.expander(f"Agent Definition JSON — {ag['agent_name']}", expanded=True):
                st.json(def_data or {})
                if st.button("Close Config"):
                    st.session_state.pop("fleet_inspect_agent", None)
                    st.rerun()
