from __future__ import annotations

import time
import streamlit as st

from backend.app.services.database import get_db
from frontend.components import navigate_to, render_sonar_html, status_badge


def render_mission_control() -> None:
    db = get_db()
    runs = db.list_runs(limit=50)

    hc1, hc2 = st.columns([2.5, 1.5], vertical_alignment="center")
    with hc1:
        st.markdown(
            """
            <h1 style="margin-bottom:0.2rem;">Mission Control</h1>
            <p style="color:#94A3B8;font-size:0.9rem;margin:0;">
              ForgeAI is engineering your autonomous agent.
            </p>
            """,
            unsafe_allow_html=True,
        )

    if not runs:
        st.info("No factory runs yet. Start one in **Agent Studio**.")
        return

    run_ids = [r["run_id"] for r in runs]
    default_id = st.session_state.get("selected_run_id")
    if default_id not in run_ids:
        default_id = run_ids[0]

    with hc2:
        selected_id = st.selectbox(
            "Select Run",
            options=run_ids,
            index=run_ids.index(default_id),
            format_func=lambda rid: next(
                (f"{r['agent_name']} ({rid})" for r in runs if r["run_id"] == rid), rid
            ),
            label_visibility="collapsed",
        )
        st.session_state["selected_run_id"] = selected_id

    run = db.get_run(selected_id)
    stages = db.get_stages(selected_id)

    if run:
        b1, b2, b3 = st.columns([0.8, 3.5, 1.3], vertical_alignment="center")
        with b1:
            st.markdown(render_sonar_html(size=72, active=run["status"] == "running"), unsafe_allow_html=True)
        with b2:
            score_part = f" · Score: **{round(run['final_score']*100)}%**" if run["status"] == "completed" else ""
            st.markdown(
                f"### {run['agent_name']}  \n"
                f"{status_badge(run['status'])}{score_part}  \n"
                f"<span style='color:#94A3B8;font-size:0.82rem;'>{run['mission_brief']}</span>",
                unsafe_allow_html=True,
            )
        with b3:
            if run["status"] == "completed":
                if st.button("View Debrief →", type="primary", use_container_width=True):
                    navigate_to("Mission Debrief", selected_run_id=selected_id)
            elif st.button("Refresh Status", use_container_width=True):
                st.rerun()

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    for st_item in stages:
        st_status = st_item["status"]
        comp_time = (
            f" · {st_item['completed_at'].split('T')[1][:8]} UTC"
            if st_item.get("completed_at")
            else ""
        )
        st.markdown(
            f"""
            <div class="glass-card" style="padding:0.95rem 1.2rem;margin-bottom:0.6rem;">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:1rem;">
                <div>
                  <span class="mono" style="color:#22D3EE;font-size:0.82rem;">0{st_item['order']}</span>
                  <strong style="margin-left:0.5rem;font-size:1rem;">{st_item['stage_name']}</strong>
                  <div style="color:#94A3B8;font-size:0.8rem;margin-top:0.15rem;">{st_item['description']}</div>
                </div>
                <div style="text-align:right;white-space:nowrap;">
                  {status_badge(st_status)}
                  <div class="mono" style="font-size:0.7rem;color:#94A3B8;margin-top:0.25rem;">{comp_time}</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st_item.get("error"):
            st.error(st_item["error"])
        if st_item.get("logs"):
            with st.expander(f"Execution Logs — {st_item['stage_name']}", expanded=(st_status == "processing")):
                st.code("\n".join(st_item["logs"]), language="text")

    if run and run["status"] == "running":
        time.sleep(2)
        st.rerun()
