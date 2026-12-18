from __future__ import annotations

from pathlib import Path
import plotly.graph_objects as go
import streamlit as st

from backend.app.services.database import get_db
from frontend.backend_bridge import read_json_if_exists
from frontend.components import render_metric_card, status_badge


def render_deep_scan() -> None:
    db = get_db()
    runs = db.list_runs(limit=50)

    hc1, hc2 = st.columns([2.5, 1.5], vertical_alignment="center")
    with hc1:
        st.markdown(
            """
            <h1 style="margin-bottom:0.2rem;">DeepScan — Evaluation Lab</h1>
            <p style="color:#94A3B8;font-size:0.9rem;margin:0;">
              Automated QA scoring, anti-bias judge diagnostics, and test case inspection.
            </p>
            """,
            unsafe_allow_html=True,
        )

    if not runs:
        st.info("No runs available yet.")
        return

    run_ids = [r["run_id"] for r in runs]
    default_id = st.session_state.get("selected_run_id")
    if default_id not in run_ids:
        completed = next((r["run_id"] for r in runs if r["status"] == "completed"), run_ids[0])
        default_id = completed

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
    scorecard = read_json_if_exists(art_dir / "scorecard.json")
    results = read_json_if_exists(art_dir / "eval_results.json") or []
    report = read_json_if_exists(art_dir / "report.json")

    if not scorecard:
        st.info("No evaluation results available for this run yet.")
        return

    # 7 KPI Cards
    cols = st.columns(7)
    kpis = [
        ("Overall", f"{round(scorecard['overall_score']*100)}%"),
        ("Grounded", f"{round(scorecard['groundedness']*100)}%"),
        ("Factual", f"{round(scorecard['factual_correctness']*100)}%"),
        ("Refusal", f"{round(scorecard['refusal_accuracy']*100)}%"),
        ("Passed", scorecard["passed_cases"]),
        ("Failed", scorecard["failed_cases"]),
        ("Total", scorecard["total_cases"]),
    ]
    for col, (lbl, val) in zip(cols, kpis):
        with col:
            render_metric_card(lbl, val)

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    # 3 Plotly Charts
    ch1, ch2, ch3 = st.columns(3)
    with ch1:
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=["Passed", "Failed"],
                    values=[scorecard["passed_cases"], scorecard["failed_cases"]],
                    hole=0.58,
                    marker_colors=["#22D3EE", "#F87171"],
                )
            ]
        )
        fig_donut.update_layout(
            title="Pass / Fail Distribution",
            paper_bgcolor="rgba(7,26,46,0.55)",
            font=dict(color="#F8FAFC", size=11),
            height=250,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with ch2:
        iter_scs = (report or {}).get("iteration_scorecards", [scorecard])
        fig_line = go.Figure()
        fig_line.add_trace(go.Scatter(
            x=[f"Iter {s['iteration']}" for s in iter_scs],
            y=[round(s["overall_score"] * 100, 1) for s in iter_scs],
            mode="lines+markers",
            name="Overall",
            line=dict(color="#22D3EE", width=3),
        ))
        fig_line.add_trace(go.Scatter(
            x=[f"Iter {s['iteration']}" for s in iter_scs],
            y=[round(s["groundedness"] * 100, 1) for s in iter_scs],
            mode="lines+markers",
            name="Groundedness",
            line=dict(color="#38BDF8", width=2),
        ))
        fig_line.update_layout(
            title="Iteration Performance (%)",
            paper_bgcolor="rgba(7,26,46,0.55)",
            plot_bgcolor="rgba(4,18,34,0.45)",
            font=dict(color="#F8FAFC", size=11),
            yaxis=dict(range=[0, 105], gridcolor="rgba(148,163,184,0.16)"),
            height=250,
            margin=dict(l=20, r=10, t=40, b=20),
        )
        st.plotly_chart(fig_line, use_container_width=True)

    with ch3:
        fb = scorecard.get("failure_breakdown", {})
        fig_bar = go.Figure(
            data=[
                go.Bar(
                    x=[k.replace("_", " ") for k in fb.keys()],
                    y=list(fb.values()),
                    marker_color="#38BDF8",
                )
            ]
        )
        fig_bar.update_layout(
            title="Failure Categories",
            paper_bgcolor="rgba(7,26,46,0.55)",
            plot_bgcolor="rgba(4,18,34,0.45)",
            font=dict(color="#F8FAFC", size=11),
            yaxis=dict(dtick=1, gridcolor="rgba(148,163,184,0.16)"),
            height=250,
            margin=dict(l=20, r=10, t=40, b=20),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # Test Case Explorer & Inspector
    exp_col, det_col = st.columns([1.2, 1.0], gap="large")
    with exp_col:
        st.markdown("### Test Case Explorer")
        fc1, fc2 = st.columns([2, 1])
        with fc1:
            q_search = st.text_input("Search test ID or question", placeholder="Filter...", label_visibility="collapsed")
        with fc2:
            status_filter = st.selectbox("Status", ["All", "Passed", "Failed"], label_visibility="collapsed")

        filtered = [
            r for r in results
            if (status_filter == "All" or (status_filter == "Passed" and r["passed"]) or (status_filter == "Failed" and not r["passed"]))
            and (not q_search or q_search.lower() in r["question"].lower() or q_search.lower() in r["test_id"].lower())
        ]

        if filtered:
            case_ids = [r["test_id"] for r in filtered]
            sel_case_id = st.radio(
                "Select a test case to inspect",
                options=case_ids,
                format_func=lambda tid: next(
                    f"{'✅' if x['passed'] else '❌'} {x['test_id']} [{x['case_type']}] ({round(x['overall_score']*100)}%) — {x['question'][:75]}"
                    for x in filtered if x["test_id"] == tid
                ),
            )
            selected_case = next(x for x in filtered if x["test_id"] == sel_case_id)
        else:
            selected_case = None
            st.info("No matching test cases.")

    with det_col:
        st.markdown("### Case Inspector")
        if selected_case:
            st.markdown(
                f"**{selected_case['test_id']}** · `{selected_case['case_type']}` · "
                f"{status_badge('pass' if selected_case['passed'] else 'fail')}",
                unsafe_allow_html=True,
            )
            st.markdown(f"**Question:** {selected_case['question']}")
            st.markdown("**Generated Response:**")
            st.info(selected_case["generated_response"])
            st.markdown(f"**Expected Behavior:** {selected_case['expected_behavior']}")
            if selected_case.get("expected_key_facts"):
                st.markdown("**Expected Key Facts:** " + ", ".join(f"`{f}`" for f in selected_case["expected_key_facts"]))
            st.markdown(f"**Judge Explanation:** {selected_case['judge_explanation']}")
            if selected_case.get("failure_category") and selected_case["failure_category"] != "none":
                st.warning(f"Failure Classification: `{selected_case['failure_category']}`")
            if selected_case.get("retrieved_sources"):
                with st.expander("Retrieved Document Sources"):
                    for s in selected_case["retrieved_sources"]:
                        st.markdown(f"**{s['filename']}** (score `{s['score']}`)")
                        st.caption(s["text"])
