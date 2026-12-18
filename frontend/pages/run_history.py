from __future__ import annotations

from pathlib import Path
import streamlit as st

from backend.app.services.database import get_db
from frontend.components import navigate_to, status_badge


def render_run_history() -> None:
    db = get_db()
    runs = db.list_runs(limit=100)

    st.markdown(
        """
        <h1 style="margin-bottom:0.2rem;">Run History</h1>
        <p style="color:#94A3B8;font-size:0.9rem;margin-bottom:1.25rem;">
          Audit previous ForgeAI factory executions, inspect evaluations, and download artifacts.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if not runs:
        st.info("No factory runs found. Start one in **Agent Studio**.")
        return

    for r in runs:
        score_str = f"{round(r['final_score']*100)}%" if r["status"] == "completed" else "—"
        c1, c2, c3, c4 = st.columns([2.6, 1.4, 1.2, 2.2], vertical_alignment="center")
        with c1:
            st.markdown(
                f"**{r['agent_name']}**  \n"
                f"<span class='mono' style='font-size:0.75rem;color:#22D3EE;'>{r['run_id']}</span> · "
                f"<span class='mono' style='font-size:0.72rem;color:#94A3B8;'>{r['created_at'].replace('T',' ')[:19]}</span>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(status_badge(r["status"]), unsafe_allow_html=True)
        with c3:
            st.markdown(f"<span class='mono'>Score: {score_str}<br>Iters: {r['iterations']}</span>", unsafe_allow_html=True)
        with c4:
            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("Pipeline", key=f"hist_pipe_{r['run_id']}", use_container_width=True):
                    navigate_to("Mission Control", selected_run_id=r["run_id"])
            with b2:
                if r["status"] == "completed" and st.button("Evals", key=f"hist_ev_{r['run_id']}", use_container_width=True):
                    navigate_to("DeepScan Lab", selected_run_id=r["run_id"])
            with b3:
                rep_path = Path(r["artifact_dir"]) / "report.json"
                if r["status"] == "completed" and rep_path.exists():
                    st.download_button(
                        "Report",
                        data=rep_path.read_bytes(),
                        file_name=f"{r['run_id']}_report.json",
                        mime="application/json",
                        key=f"hist_dl_{r['run_id']}",
                        use_container_width=True,
                    )
        st.markdown('<div style="height:1px;background:#E2E8F0;margin:0.35rem 0;"></div>', unsafe_allow_html=True)
