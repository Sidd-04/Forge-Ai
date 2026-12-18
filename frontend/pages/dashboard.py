from __future__ import annotations

from pathlib import Path
import plotly.graph_objects as go
import streamlit as st

from backend.app.services.database import get_db
from backend.app.services.llm_client import get_llm_client
from frontend.backend_bridge import read_json_if_exists
from frontend.components import navigate_to, render_metric_card, render_sonar_html, status_badge


def render_dashboard() -> None:
    db = get_db()
    metrics = db.get_dashboard_metrics()
    runs = db.list_runs(limit=10)
    agents = db.list_agents()[:6]
    llm_status = get_llm_client().get_status()

    latest_scorecard = None
    for r in runs:
        if r["status"] == "completed":
            sc = read_json_if_exists(Path(r["artifact_dir"]) / "scorecard.json")
            if sc:
                latest_scorecard = sc
                break

    # Hero Section
    hero_left, hero_right = st.columns([3.0, 1.3], vertical_alignment="center")
    with hero_left:
        st.markdown(
            '<div class="glass-card" style="padding:1.75rem 1.85rem;background:rgba(6,24,44,0.78);border:1px solid rgba(34,211,238,0.28);">'
            '<div class="badge badge-cyan" style="margin-bottom:0.85rem;">AUTONOMOUS AI AGENT FACTORY</div>'
            '<h1 style="font-size:2.45rem;line-height:1.12;margin:0 0 0.7rem 0;color:#FFFFFF;">'
            'Navigate the Future of <span style="color:#22D3EE;">Intelligent Agents.</span>'
            '</h1>'
            '<p style="color:#CBD5E1;font-size:0.98rem;max-width:660px;margin:0;line-height:1.6;">'
            'Transform your knowledge and ideas into intelligent, tested, production-ready AI agents. '
            'ForgeAI interviews, grounds, generates, evaluates, optimizes, and ships with evidence.'
            '</p></div>',
            unsafe_allow_html=True,
        )
        if not llm_status.get("reachable"):
            st.warning(llm_status.get("message", "LLM provider not configured."))

        b1, b2, _ = st.columns([1.2, 1.2, 2.6])
        with b1:
            if st.button("Build New Agent →", type="primary", use_container_width=True):
                navigate_to("Agent Studio")
        with b2:
            if st.button("Explore Agent Runs", use_container_width=True):
                navigate_to("Run History")

    with hero_right:
        st.markdown(render_sonar_html(size=228, active=True), unsafe_allow_html=True)

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    # 4 Metric Cards
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card("Agents Generated", metrics["agents_generated"])
    with m2:
        render_metric_card("Evaluation Runs", metrics["evaluation_runs"])
    with m3:
        render_metric_card("Avg Evaluation Score", f"{round(metrics['average_evaluation_score'] * 100)}%")
    with m4:
        render_metric_card("Successful Builds", metrics["successful_builds"])

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    # Performance Chart + Latest Scorecard
    c_left, c_right = st.columns([2, 1])
    with c_left:
        st.markdown('<div class="glass-card"><h3 style="margin:0 0 0.25rem 0;font-size:1.05rem;">Agent Performance Trajectory</h3><p style="color:#94A3B8;font-size:0.8rem;margin:0;">Initial baseline vs. post-optimization score (%)</p></div>', unsafe_allow_html=True)
        completed = [r for r in runs if r["status"] == "completed"][:8][::-1]
        if completed:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name="Initial (%)",
                x=[r["agent_name"][:16] for r in completed],
                y=[round((r["initial_score"] or 0) * 100, 1) for r in completed],
                marker_color="#38BDF8",
            ))
            fig.add_trace(go.Bar(
                name="Final (%)",
                x=[r["agent_name"][:16] for r in completed],
                y=[round((r["final_score"] or 0) * 100, 1) for r in completed],
                marker_color="#22D3EE",
            ))
            fig.update_layout(
                barmode="group",
                paper_bgcolor="rgba(7,26,46,0.55)",
                plot_bgcolor="rgba(4,18,34,0.45)",
                font=dict(color="#F8FAFC", size=11),
                yaxis=dict(range=[0, 105], gridcolor="rgba(148,163,184,0.16)"),
                xaxis=dict(gridcolor="rgba(148,163,184,0.08)"),
                height=265,
                margin=dict(l=20, r=15, t=20, b=25),
                legend=dict(orientation="h", y=1.12),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No completed evaluation runs yet. Launch your first build in **Agent Studio**.")

    with c_right:
        st.markdown('<div class="glass-card"><h3 style="margin:0 0 0.25rem 0;font-size:1.05rem;">Latest Evaluation Scorecard</h3><p style="color:#94A3B8;font-size:0.8rem;margin:0;">Most recent completed factory run</p></div>', unsafe_allow_html=True)
        if latest_scorecard:
            for lbl, key in [
                ("Overall Score", "overall_score"),
                ("Groundedness", "groundedness"),
                ("Factual Correctness", "factual_correctness"),
                ("Refusal Accuracy", "refusal_accuracy"),
            ]:
                pct = round(latest_scorecard.get(key, 0) * 100)
                st.markdown(f"<div style='display:flex;justify-content:space-between;font-size:0.8rem;margin-top:0.35rem;'><span style='color:#CBD5E1;'>{lbl}</span><span class='mono' style='color:#22D3EE;font-weight:600;'>{pct}%</span></div>", unsafe_allow_html=True)
                st.progress(min(100, max(0, pct)) / 100.0)
            st.caption(f"Passed: {latest_scorecard['passed_cases']}/{latest_scorecard['total_cases']}")
            if st.button("Inspect in DeepScan →", key="dash_deepscan", use_container_width=True):
                navigate_to("DeepScan Lab", selected_run_id=latest_scorecard["run_id"])
        else:
            st.info("Scorecard metrics will appear here once an agent completes evaluation.")

    # Recent Runs & Active Fleet
    r_col, a_col = st.columns(2)
    with r_col:
        st.markdown("#### Recent Factory Runs")
        if runs:
            for r in runs[:5]:
                score_txt = f"{round(r['final_score'] * 100)}%" if r["status"] == "completed" else r["status"].upper()
                c1, c2 = st.columns([3.5, 1.3])
                with c1:
                    st.markdown(f"**{r['agent_name']}** · `{r['run_id']}`  \n{status_badge(r['status'])} · {score_txt}", unsafe_allow_html=True)
                with c2:
                    if st.button("Inspect", key=f"dash_run_{r['run_id']}", use_container_width=True):
                        navigate_to("Mission Control", selected_run_id=r["run_id"])
        else:
            st.caption("No factory runs recorded yet.")

    with a_col:
        st.markdown("#### Active Agent Fleet")
        if agents:
            for a in agents[:5]:
                c1, c2 = st.columns([3.5, 1.3])
                with c1:
                    st.markdown(f"**{a['agent_name']}** ({a['category']})  \n<span class='badge badge-cyan'>{round(a['evaluation_score']*100)}%</span>", unsafe_allow_html=True)
                with c2:
                    if st.button("Chat", key=f"dash_agt_{a['agent_id']}", use_container_width=True):
                        navigate_to("Agent Console", selected_agent_id=a["agent_id"])
        else:
            st.caption("No agents deployed yet.")
