from __future__ import annotations

import streamlit as st

from backend.app.services.llm_client import get_llm_client

NAV_GROUPS = [
    ("COMMAND", [
        ("Dashboard", "Dashboard"),
        ("Agent Studio", "Agent Studio"),
        ("Mission Control", "Mission Control"),
    ]),
    ("INTELLIGENCE", [
        ("DeepScan Lab", "DeepScan Lab"),
        ("Agent Fleet", "Agent Fleet"),
        ("Agent Console", "Agent Console"),
    ]),
    ("TELEMETRY", [
        ("Mission Debrief", "Mission Debrief"),
        ("Run History", "Run History"),
        ("Settings", "Settings"),
    ]),
]


def navigate_to(page_name: str, **params: str) -> None:
    st.session_state["current_page"] = page_name
    for k, v in params.items():
        st.session_state[k] = v
    st.rerun()


def render_sonar_html(size: int = 175, active: bool = True) -> str:
    sweep_cls = "radar-sweep" if active else ""
    ring_cls = "sonar-ring" if active else ""
    r1 = int(size * 0.74)
    r2 = int(size * 0.48)
    center_sz = max(24, int(size * 0.18))
    dot_sz = max(7, int(size * 0.055))
    return (
        f'<div style="position:relative;flex-shrink:0;width:{size}px;height:{size}px;border-radius:9999px;'
        f'background:rgba(4,18,34,0.75);border:1px solid rgba(34,211,238,0.38);'
        f'box-shadow:0 0 36px -10px rgba(34,211,238,0.35);'
        f'display:flex;align-items:center;justify-content:center;">'
        f'<svg style="position:absolute;inset:0;width:100%;height:100%;opacity:0.45;" viewBox="0 0 100 100">'
        f'<circle cx="50" cy="50" r="46" fill="none" stroke="#22D3EE" stroke-width="0.5" stroke-dasharray="1.5 3.5" />'
        f'<line x1="50" y1="4" x2="50" y2="96" stroke="#38BDF8" stroke-width="0.35" stroke-opacity="0.5" />'
        f'<line x1="4" y1="50" x2="96" y2="50" stroke="#38BDF8" stroke-width="0.35" stroke-opacity="0.5" />'
        f'</svg>'
        f'<div class="{ring_cls}" style="position:absolute;width:{r1}px;height:{r1}px;border-radius:9999px;border:1px solid rgba(34,211,238,0.30);"></div>'
        f'<div class="{ring_cls}" style="position:absolute;width:{r2}px;height:{r2}px;border-radius:9999px;border:1px solid rgba(34,211,238,0.30);"></div>'
        f'<div class="{sweep_cls}" style="position:absolute;inset:4px;border-radius:9999px;background:conic-gradient(from 0deg, rgba(34,211,238,0.34) 0deg, rgba(56,189,248,0.12) 45deg, transparent 78deg, transparent 360deg);"></div>'
        f'<span style="position:absolute;top:24%;right:26%;width:6px;height:6px;border-radius:9999px;background:#67E8F9;box-shadow:0 0 8px #67E8F9;"></span>'
        f'<span style="position:absolute;bottom:26%;left:24%;width:5px;height:5px;border-radius:9999px;background:#38BDF8;box-shadow:0 0 8px #38BDF8;"></span>'
        f'<div style="position:relative;z-index:5;width:{center_sz}px;height:{center_sz}px;border-radius:9999px;background:#071A2E;border:1px solid rgba(34,211,238,0.7);display:flex;align-items:center;justify-content:center;">'
        f'<div style="width:{dot_sz}px;height:{dot_sz}px;border-radius:9999px;background:#22D3EE;"></div>'
        f'</div></div>'
    )


def status_badge(status: str) -> str:
    s = status.lower()
    if s in {"completed", "ready", "supported", "pass"}:
        cls = "badge-cyan"
    elif s in {"processing", "running", "partially_supported"}:
        cls = "badge-blue"
    elif s in {"interviewing", "created", "pending"}:
        cls = "badge-muted"
    elif s in {"failed", "unsupported", "fail"}:
        cls = "badge-red"
    else:
        cls = "badge-amber"
    return f'<span class="badge {cls}">{status.upper()}</span>'


def render_metric_card(label: str, value: str | int, subtext: str = "") -> None:
    sub_html = f'<div style="font-size:0.75rem;color:#94A3B8;margin-top:0.25rem;">{subtext}</div>' if subtext else ""
    st.markdown(
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'{sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_left_sidebar() -> str:
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Dashboard"

    current = st.session_state["current_page"]
    llm_status = get_llm_client().get_status()
    online = llm_status.get("reachable", False)
    dot_color = "#22D3EE" if online else "#F59E0B"
    status_label = "ONLINE" if online else "SETUP"

    with st.sidebar:
        st.markdown(
            '<div style="display:flex;align-items:center;gap:11px;padding:0.2rem 0.25rem 1rem 0.25rem;'
            'border-bottom:1px solid rgba(56,189,248,0.2);margin-bottom:0.85rem;">'
            '<div style="width:38px;height:38px;border-radius:10px;background:rgba(34,211,238,0.16);border:1px solid rgba(34,211,238,0.45);'
            'display:flex;align-items:center;justify-content:center;">'
            '<svg viewBox="0 0 36 36" width="22" height="22" fill="none">'
            '<path d="M4 21C8 15 13 15 18 21C23 27 28 27 32 21" stroke="#22D3EE" stroke-width="2.5" stroke-linecap="round"/>'
            '<path d="M6 14C10 9 14 9 18 14C22 19 26 19 30 14" stroke="#67E8F9" stroke-width="2" stroke-linecap="round"/>'
            '<circle cx="18" cy="14" r="2.2" fill="#38BDF8"/>'
            '</svg></div>'
            '<div>'
            '<div style="font-family:\'Plus Jakarta Sans\',sans-serif;font-weight:700;font-size:1.08rem;color:#FFFFFF;letter-spacing:0.04em;line-height:1;">'
            'FORGE<span style="color:#22D3EE;">AI</span></div>'
            '<div style="font-size:0.62rem;letter-spacing:0.14em;color:#94A3B8;text-transform:uppercase;margin-top:3px;">'
            'Intelligent Agent Factory</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )

        for group_label, items in NAV_GROUPS:
            st.markdown(
                f"<div style='font-size:0.65rem;font-weight:600;letter-spacing:0.16em;color:#64748B;margin:0.8rem 0 0.35rem 0.35rem;'>{group_label}</div>",
                unsafe_allow_html=True,
            )
            for page_id, btn_label in items:
                btn_type = "primary" if current == page_id else "secondary"
                if st.button(btn_label, key=f"side_{page_id}", type=btn_type, use_container_width=True):
                    st.session_state["current_page"] = page_id
                    st.rerun()

        st.markdown(
            f'<div style="margin-top:1.25rem;padding-top:0.85rem;border-top:1px solid rgba(56,189,248,0.18);">'
            f'<div style="border-radius:10px;background:rgba(4,18,34,0.75);border:1px solid rgba(56,189,248,0.22);padding:0.75rem;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;font-size:0.74rem;">'
            f'<span style="color:#94A3B8;font-weight:500;">LLM Engine</span>'
            f'<span class="mono" style="color:{dot_color};font-size:0.68rem;font-weight:600;">● {status_label}</span>'
            f'</div>'
            f'<div class="mono" style="font-size:0.72rem;color:#F8FAFC;margin-top:0.3rem;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">'
            f'{llm_status.get("provider","groq").upper()} · {llm_status.get("model","")}'
            f'</div></div>'
            f'<div style="font-size:0.68rem;color:#94A3B8;margin-top:0.65rem;text-align:center;">'
            f'Explore · Engineer · Evaluate · Evolve'
            f'</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div style="display:flex;align-items:center;justify-content:space-between;'
        f'padding:0.6rem 1.15rem;margin-bottom:1.2rem;border-radius:12px;'
        f'background:rgba(7,26,46,0.72);backdrop-filter:blur(14px);border:1px solid rgba(56,189,248,0.22);">'
        f'<div class="mono" style="font-size:0.74rem;color:#94A3B8;display:flex;align-items:center;gap:8px;">'
        f'<span style="width:7px;height:7px;border-radius:9999px;background:#22D3EE;"></span>'
        f'<span style="font-weight:600;color:#FFFFFF;">MARITIME AI COMMAND CENTRE</span>'
        f'<span style="color:rgba(56,189,248,0.4);">/</span>'
        f'<span style="color:#67E8F9;font-weight:600;">{current.upper()}</span>'
        f'</div>'
        f'<div class="mono" style="font-size:0.72rem;color:{dot_color};font-weight:600;">● {status_label} · {llm_status.get("model","")}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    return st.session_state["current_page"]
