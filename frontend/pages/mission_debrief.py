from __future__ import annotations

from pathlib import Path
import plotly.graph_objects as go
import streamlit as st

from backend.app.services.database import get_db
from frontend.backend_bridge import read_json_if_exists
from frontend.components import render_metric_card, status_badge

ARTIFACT_FILES = [
    "requirements.json",
    "agent_definition.json",
    "eval_dataset.json",
    "iteration_logs.json",
    "scorecard.json",
    "report.json",
]


def render_mission_debrief() -> None:
    db = get_db()
    runs = db.list_runs(limit=50)

    hc1, hc2 = st.columns([2.5, 1.5], vertical_alignment="center")
    with hc1:
        st.markdown(
            """
            <h1 style="margin-bottom:0.2rem;">Mission Debrief</h1>
            <p style="color:#94A3B8;font-size:0.9rem;margin:0;">
              Honest, evidence-based quality report and downloadable factory artifacts.
            </p>
            """,
            unsafe_allow_html=True,
        )

    if not runs:
        st.info("No factory runs available yet.")
        return

    run_ids = [r["run_id"] for r in runs]
    default_id = st.session_state.get("selected_run_id")
    if default_id not in run_ids:
        default_id = next((r["run_id"] for r in runs if r["status"] == "completed"), run_ids[0])

    with hc2:
        selected_id = st.selectbox(
            "Select Run",
            options=run_ids,
            index=run_ids.index(default_id),
            format_func=lambda rid: next((f"{r['agent_name']} ({rid})" for r in runs if r["run_id"] == rid), rid),
            label_visibility="collapsed",
        )
        st.session_state["selected_run_id"] = selected_id

    run = db.get_run(selected_id)
    art_dir = Path(run["artifact_dir"])
    report = read_json_if_exists(art_dir / "report.json")

    if not report:
        st.info("No quality report generated for this run yet.")
        return

    # 5 Summary KPIs
    k1, k2, k3, k4, k5 = st.columns(5)
    delta_pct = round(report["improvement_delta"] * 100)
    with k1:
        render_metric_card("Final Score", f"{round(report['final_score']*100)}%")
    with k2:
        render_metric_card("Initial Score", f"{round(report['initial_score']*100)}%")
    with k3:
        render_metric_card("Improvement", f"{'+' if delta_pct >= 0 else ''}{delta_pct}%")
    with k4:
        render_metric_card("Iterations", report["iterations_completed"])
    with k5:
        render_metric_card("Passed / Total", f"{report['passed_cases']}/{report['total_test_cases']}")

    st.markdown(
        f"""
        <div class="glass-card" style="margin-top:0.75rem;">
          <div style="font-size:0.8rem;font-weight:600;color:#22D3EE;margin-bottom:0.35rem;">
            HONEST QUALITY ASSESSMENT
          </div>
          <p style="margin:0;font-size:0.92rem;line-height:1.55;color:#FFFFFF;">{report['honest_assessment']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        iter_scs = report.get("iteration_scorecards", [])
        fig = go.Figure()
        x_lbls = ["Baseline" if s["iteration"] == 0 else f"Iter {s['iteration']}" for s in iter_scs]
        fig.add_trace(go.Scatter(x=x_lbls, y=[round(s["overall_score"]*100, 1) for s in iter_scs], name="Overall", line=dict(color="#22D3EE", width=3)))
        fig.add_trace(go.Scatter(x=x_lbls, y=[round(s["groundedness"]*100, 1) for s in iter_scs], name="Groundedness", line=dict(color="#38BDF8", width=2)))
        fig.add_trace(go.Scatter(x=x_lbls, y=[round(s["factual_correctness"]*100, 1) for s in iter_scs], name="Factual", line=dict(color="#94A3B8", width=2)))
        fig.update_layout(
            title="Iteration Comparison (%)",
            paper_bgcolor="rgba(7,26,46,0.55)",
            plot_bgcolor="rgba(4,18,34,0.45)",
            font=dict(color="#F8FAFC", size=11),
            yaxis=dict(range=[0, 105], gridcolor="rgba(148,163,184,0.16)"),
            height=280,
            margin=dict(l=20, r=10, t=40, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("### Groundability Guard Summary")
        gs = report.get("groundability_summary")
        if gs:
            st.markdown(
                f"Supported: **{gs['supported_count']}** · Partial: **{gs['partially_supported_count']}** · Unsupported: **{gs['unsupported_count']}**"
            )
            for it in gs.get("items", []):
                st.markdown(
                    f"<div class='glass-card' style='padding:0.65rem 0.9rem;margin-bottom:0.4rem;'>"
                    f"<div style='display:flex;justify-content:space-between;'><strong>{it['requirement']}</strong>{status_badge(it['status'])}</div>"
                    f"<div style='font-size:0.78rem;color:#94A3B8;margin-top:0.2rem;'>{it['explanation']}</div></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No groundability summary recorded.")

    l1, l2 = st.columns(2)
    with l1:
        st.markdown("### Critic–Optimizer Iteration Logs")
        logs = report.get("optimization_logs", [])
        if logs:
            for log in logs:
                st.markdown(
                    f"<div class='glass-card' style='padding:0.75rem 1rem;margin-bottom:0.45rem;'>"
                    f"<div class='mono' style='font-size:0.75rem;color:#22D3EE;'>Iteration {log['iteration']} · {log['failure_category']} ({round(log['previous_score']*100)}% → {round(log['new_score']*100)}%)</div>"
                    f"<div style='font-size:0.84rem;font-weight:600;margin-top:0.2rem;'>{log['targeted_change']}</div>"
                    f"<div style='font-size:0.78rem;color:#94A3B8;margin-top:0.15rem;'>{log['reason']}</div></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No optimization iterations were required.")

    with l2:
        st.markdown("### Remaining Failures & Known Limitations")
        for lim in report.get("known_limitations", []):
            st.markdown(f"- {lim}")
        for f in report.get("remaining_failures", []):
            st.warning(f"**{f['test_id']}** ({f['failure_category']} · {round(f['score']*100)}%): {f['question']} — {f['judge_explanation']}")

    st.markdown("### Downloadable Factory Artifacts")
    dl_cols = st.columns(len(ARTIFACT_FILES))
    for col, fname in zip(dl_cols, ARTIFACT_FILES):
        fpath = art_dir / fname
        with col:
            if fpath.exists():
                st.download_button(
                    fname,
                    data=fpath.read_bytes(),
                    file_name=fname,
                    mime="application/json",
                    use_container_width=True,
                )
            else:
                st.button(fname, disabled=True, use_container_width=True)
