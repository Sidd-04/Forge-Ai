from __future__ import annotations

import html
from pathlib import Path
import streamlit as st

from backend.app.models.schemas import InterviewAnswer
from backend.app.services.database import get_db
from frontend.backend_bridge import (
    create_new_run,
    generate_questions_for_run,
    launch_factory_async,
    save_and_process_uploads,
)
from frontend.components import navigate_to


def render_studio() -> None:
    st.markdown(
        '<h1 style="margin-bottom:0.2rem;">Forge New Intelligence</h1>'
        '<p style="color:#CBD5E1;font-size:0.92rem;margin-bottom:1.25rem;">'
        'Describe your mission. Upload your knowledge. Let ForgeAI build the agent.</p>',
        unsafe_allow_html=True,
    )

    db = get_db()
    run_id = st.session_state.get("studio_run_id")
    step = st.session_state.get("studio_step", "brief")

    left, right = st.columns([1.28, 1.0], gap="large")

    with left:
        if step == "brief":
            c1, c2 = st.columns([2, 1])
            with c1:
                agent_name = st.text_input(
                    "Agent Name",
                    value=st.session_state.get("studio_name", ""),
                    placeholder="e.g. HR Policy Assistant",
                )
            with c2:
                category = st.text_input(
                    "Domain Category",
                    value=st.session_state.get("studio_cat", "General"),
                    placeholder="HR, Maritime, Ops",
                )
            st.session_state["studio_name"] = agent_name
            st.session_state["studio_cat"] = category

            mission_brief = st.text_area(
                "Natural-Language Mission Brief",
                value=st.session_state.get("studio_brief", ""),
                height=120,
                placeholder="Describe what the agent should do, who will use it, what it must answer, and what it must refuse...",
            )
            st.session_state["studio_brief"] = mission_brief

            uploaded = st.file_uploader(
                "Knowledge Documents (PDF, DOCX, TXT, CSV)",
                type=["pdf", "docx", "txt", "csv", "md"],
                accept_multiple_files=True,
            )

            if uploaded:
                if st.button("Process & Attach Uploaded Documents", use_container_width=True):
                    if not agent_name.strip() or len(mission_brief.strip()) < 10:
                        st.error("Enter an Agent Name and a Mission Brief (at least 10 characters) first.")
                    else:
                        try:
                            if not run_id:
                                run = create_new_run(agent_name, mission_brief, category)
                                run_id = run["run_id"]
                                st.session_state["studio_run_id"] = run_id
                            with st.spinner("Extracting and chunking documents..."):
                                save_and_process_uploads(run_id, uploaded)
                            st.success(f"Processed {len(uploaded)} document(s) for run `{run_id}`.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

            docs = db.list_documents(run_id) if run_id else []
            if docs:
                st.markdown(f"**Uploaded Documents ({len(docs)})**")
                for d in docs:
                    dc1, dc2 = st.columns([4.5, 1])
                    with dc1:
                        st.markdown(
                            f"<div class='glass-card' style='padding:0.65rem 0.9rem;margin-bottom:0.4rem;'>"
                            f"<strong>{d['filename']}</strong><br>"
                            f"<span class='mono' style='font-size:0.72rem;color:#94A3B8;'>"
                            f"{d['file_type'].upper()} · {d['size_bytes']/1024:.1f} KB · {d['chunk_count']} chunks"
                            f"</span></div>",
                            unsafe_allow_html=True,
                        )
                    with dc2:
                        if st.button("Remove", key=f"rm_{d['doc_id']}", use_container_width=True):
                            deleted = db.delete_document(run_id, d["doc_id"])
                            if deleted:
                                Path(deleted["path"]).unlink(missing_ok=True)
                            st.rerun()

            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
            if st.button("Continue to Intake Interview →", type="primary", use_container_width=True):
                if not run_id or not docs:
                    st.error("Upload and process at least one knowledge document before continuing.")
                else:
                    try:
                        with st.spinner("Intake Interviewer inspecting brief & documents..."):
                            qs = generate_questions_for_run(run_id)
                        st.session_state["studio_questions"] = qs
                        st.session_state["studio_step"] = "interview"
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Failed to generate clarifying questions: {exc}")

        else:
            # Step 2: Intake Interview
            hc1, hc2 = st.columns([3, 1])
            with hc1:
                st.markdown("### Intake Interviewer (Max 5 Questions)")
                st.caption("Answer these dynamically generated clarifying questions to lock requirements.")
            with hc2:
                if st.button("← Edit Brief"):
                    st.session_state["studio_step"] = "brief"
                    st.rerun()

            qs = st.session_state.get("studio_questions", [])
            answers_list: list[InterviewAnswer] = []
            for idx, q in enumerate(qs, start=1):
                st.markdown(f"**{idx}. {q['question']}**")
                if q.get("rationale"):
                    st.caption(q["rationale"])
                opts = q.get("suggested_options") or []
                default_val = opts[0] if opts else ""
                ans = st.text_input(
                    f"Answer {idx}",
                    value=default_val,
                    key=f"ans_{q['question_id']}",
                    label_visibility="collapsed",
                )
                if opts:
                    st.caption("Suggested: " + " · ".join(opts))
                answers_list.append(
                    InterviewAnswer(
                        question_id=q["question_id"],
                        question=q["question"],
                        answer=ans.strip() or "Use standard best-practice defaults.",
                    )
                )

            if st.button("Initialize Agent Factory →", type="primary", use_container_width=True):
                try:
                    launch_factory_async(run_id, answers_list)
                    # Clear studio draft state for next run
                    st.session_state["studio_step"] = "brief"
                    st.session_state.pop("studio_run_id", None)
                    st.session_state.pop("studio_questions", None)
                    navigate_to("Mission Control", selected_run_id=run_id)
                except Exception as exc:
                    st.error(str(exc))

    with right:
        docs = db.list_documents(run_id) if run_id else []
        has_csv = any(d["file_type"].lower() == "csv" for d in docs)
        brief_raw = st.session_state.get("studio_brief", "").strip()
        brief_preview = html.escape(brief_raw) if brief_raw else "Waiting for natural-language brief..."
        sources_html = (
            " ".join(f"<span class='badge badge-cyan'>{html.escape(d['filename'])}</span>" for d in docs)
            if docs
            else "<span style='color:#94A3B8;font-size:0.88rem;'>No documents uploaded yet</span>"
        )
        csv_badge = "<span class='badge badge-blue'>csv_lookup</span> " if has_csv else ""

        preview_html = (
            '<div class="glass-card" style="padding:1.6rem 1.75rem;background:rgba(7,26,46,0.76);overflow:hidden;">'
            '<div style="padding-bottom:1rem;margin-bottom:1.15rem;border-bottom:1px solid rgba(56,189,248,0.18);">'
            '<h3 style="margin:0;font-size:1.22rem;color:#FFFFFF;">Mission Preview</h3>'
            '<div style="font-size:0.84rem;color:#94A3B8;margin-top:0.2rem;">Live telemetry &amp; agent blueprint</div>'
            '</div>'
            '<div style="margin-bottom:1.15rem;">'
            '<div style="font-size:0.74rem;font-weight:600;text-transform:uppercase;letter-spacing:0.08em;color:#67E8F9;margin-bottom:0.35rem;">Mission Objective</div>'
            f'<p style="font-size:0.92rem;color:#F8FAFC;margin:0;line-height:1.58;overflow-wrap:break-word;word-break:break-word;">{brief_preview}</p>'
            '</div>'
            '<div style="margin-bottom:1.15rem;">'
            '<div style="font-size:0.74rem;font-weight:600;text-transform:uppercase;letter-spacing:0.08em;color:#67E8F9;margin-bottom:0.45rem;">Knowledge Sources</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:0.45rem;">{sources_html}</div>'
            '</div>'
            '<div style="margin-bottom:1.2rem;">'
            '<div style="font-size:0.74rem;font-weight:600;text-transform:uppercase;letter-spacing:0.08em;color:#67E8F9;margin-bottom:0.45rem;">Potential Tools</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:0.45rem;">{csv_badge}<span class="badge badge-muted">Dynamic Tool Selection</span></div>'
            '</div>'
            '<div style="padding-top:1rem;border-top:1px solid rgba(56,189,248,0.16);">'
            '<div style="font-size:0.74rem;font-weight:600;text-transform:uppercase;letter-spacing:0.08em;color:#67E8F9;margin-bottom:0.6rem;">8-Stage Autonomous Pipeline</div>'
            '<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0.45rem 0.9rem;font-size:0.85rem;color:#CBD5E1;line-height:1.45;">'
            '<div>1. Intake Interviewer</div><div>2. Document Intel</div>'
            '<div>3. Groundability Guard</div><div>4. Agent Generator</div>'
            '<div>5. Eval Generator (20+)</div><div>6. Automated Judge</div>'
            '<div>7. Critic–Optimizer</div><div>8. Quality Report</div>'
            '</div>'
            '</div>'
            '</div>'
        )
        st.markdown(preview_html, unsafe_allow_html=True)
