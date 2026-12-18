from __future__ import annotations

import base64
from pathlib import Path
import streamlit as st

OCEAN_BG_PATH = Path(__file__).resolve().parent / "assets" / "ocean_bg.jpg"


@st.cache_data(show_spinner=False)
def _load_ocean_bg_b64() -> str:
    if OCEAN_BG_PATH.exists():
        return base64.b64encode(OCEAN_BG_PATH.read_bytes()).decode("ascii")
    return ""


def inject_marine_css() -> None:
    b64 = _load_ocean_bg_b64()
    bg_layer = (
        f"linear-gradient(180deg, rgba(3, 15, 28, 0.52) 0%, rgba(4, 18, 34, 0.76) 52%, rgba(3, 12, 24, 0.90) 100%), "
        f"url('data:image/jpeg;base64,{b64}')"
        if b64
        else "radial-gradient(ellipse at top, #0B304D 0%, #041220 70%)"
    )

    st.markdown(
        f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@600;700&display=swap');

header[data-testid="stHeader"],
#MainMenu,
footer,
[data-testid="stSidebarCollapseButton"],
[data-testid="collapsedControl"] {{
    display: none !important;
}}

html, body, [data-testid="stAppViewContainer"] {{
    background-color: #030F1C !important;
    color: #F8FAFC !important;
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}}

[data-testid="stAppViewContainer"] {{
    background-image: {bg_layer} !important;
    background-size: cover !important;
    background-position: center top !important;
    background-attachment: fixed !important;
}}

/* Permanent Dark Navy Sidebar */
section[data-testid="stSidebar"] {{
    display: flex !important;
    visibility: visible !important;
    transform: none !important;
    min-width: 262px !important;
    max-width: 262px !important;
    width: 262px !important;
    background: rgba(4, 16, 30, 0.90) !important;
    backdrop-filter: blur(18px) !important;
    border-right: 1px solid rgba(56, 189, 248, 0.22) !important;
    box-shadow: 6px 0 32px rgba(2, 10, 20, 0.55) !important;
}}

section[data-testid="stSidebar"] > div:first-child {{
    padding: 1.25rem 0.9rem !important;
}}

section[data-testid="stSidebar"] .stButton > button {{
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 0.54rem 0.85rem !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
    border-radius: 10px !important;
    margin-bottom: 0.16rem !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    color: #94A3B8 !important;
    box-shadow: none !important;
}}

section[data-testid="stSidebar"] .stButton > button:hover {{
    background: rgba(14, 48, 78, 0.55) !important;
    color: #F8FAFC !important;
    border-color: rgba(56, 189, 248, 0.22) !important;
}}

section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
    background: rgba(34, 211, 238, 0.16) !important;
    color: #67E8F9 !important;
    border: 1px solid rgba(34, 211, 238, 0.42) !important;
    border-left: 3px solid #22D3EE !important;
    font-weight: 600 !important;
}}

.block-container {{
    padding: 1.65rem 2.4rem 3rem 2.4rem !important;
    max-width: 1280px !important;
}}

h1, h2, h3, h4 {{
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    letter-spacing: -0.02em;
    color: #FFFFFF !important;
}}

p, li, span, label {{
    color: #CBD5E1;
}}

code, pre, .mono {{
    font-family: 'JetBrains Mono', monospace !important;
}}

/* Translucent Deep-Ocean Blue Cards */
.glass-card {{
    box-sizing: border-box;
    width: 100%;
    max-width: 100%;
    overflow-wrap: break-word;
    word-wrap: break-word;
    background: rgba(7, 26, 46, 0.72);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 16px;
    padding: 1.35rem 1.5rem;
    box-shadow: inset 0 1px 0 rgba(186, 230, 253, 0.10), 0 14px 36px -10px rgba(2, 10, 22, 0.65);
    backdrop-filter: blur(14px);
    margin-bottom: 1rem;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}}

.glass-card:hover {{
    border-color: rgba(34, 211, 238, 0.44);
    box-shadow: inset 0 1px 0 rgba(186, 230, 253, 0.16), 0 18px 40px -10px rgba(6, 182, 212, 0.22);
}}

.metric-card {{
    position: relative;
    overflow: hidden;
    background: rgba(7, 26, 46, 0.76);
    border: 1px solid rgba(56, 189, 248, 0.24);
    border-radius: 16px;
    padding: 1.15rem 1.3rem;
    backdrop-filter: blur(14px);
    box-shadow: 0 10px 28px -10px rgba(2, 10, 22, 0.65);
}}

.metric-card::before {{
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #22D3EE, #38BDF8, transparent);
}}

.metric-label {{
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
}}

.metric-value {{
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.95rem;
    font-weight: 700;
    color: #FFFFFF;
    margin-top: 0.3rem;
    font-variant-numeric: tabular-nums;
}}

/* Status Badges */
.badge {{
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 500;
    text-transform: uppercase;
}}
.badge-cyan {{ background: rgba(34, 211, 238, 0.16); color: #67E8F9; border: 1px solid rgba(34, 211, 238, 0.4); }}
.badge-blue {{ background: rgba(56, 189, 248, 0.18); color: #93C5FD; border: 1px solid rgba(56, 189, 248, 0.42); }}
.badge-amber {{ background: rgba(245, 158, 11, 0.16); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.4); }}
.badge-red {{ background: rgba(239, 68, 68, 0.16); color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.4); }}
.badge-muted {{ background: rgba(148, 163, 184, 0.14); color: #CBD5E1; border: 1px solid rgba(148, 163, 184, 0.28); }}

/* Cyan Primary & Translucent Secondary Buttons */
.stButton > button, .stDownloadButton > button {{
    border-radius: 10px !important;
    font-weight: 500 !important;
    border: 1px solid rgba(56, 189, 248, 0.32) !important;
    background: rgba(7, 26, 46, 0.78) !important;
    color: #F8FAFC !important;
    backdrop-filter: blur(10px) !important;
    transition: all 0.18s ease !important;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    border-color: #22D3EE !important;
    color: #67E8F9 !important;
    background: rgba(12, 42, 72, 0.88) !important;
}}
.stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, #22D3EE 0%, #0EA5E9 100%) !important;
    color: #03111E !important;
    font-weight: 600 !important;
    border: none !important;
    box-shadow: 0 4px 18px -4px rgba(34, 211, 238, 0.45) !important;
}}
.stButton > button[kind="primary"]:hover {{
    filter: brightness(1.08);
    box-shadow: 0 8px 24px -4px rgba(34, 211, 238, 0.62) !important;
}}

/* Inputs, Selectboxes, File Uploader */
.stTextInput input, .stTextArea textarea, .stNumberInput input,
.stSelectbox [data-baseweb="select"] > div {{
    background-color: rgba(4, 18, 34, 0.82) !important;
    color: #F8FAFC !important;
    border: 1px solid rgba(56, 189, 248, 0.28) !important;
    border-radius: 10px !important;
}}

[data-testid="stFileUploader"] section {{
    background-color: rgba(4, 18, 34, 0.72) !important;
    border: 1.5px dashed rgba(34, 211, 238, 0.38) !important;
    border-radius: 14px !important;
}}

[data-testid="stExpander"] {{
    background-color: rgba(7, 26, 46, 0.72) !important;
    border: 1px solid rgba(56, 189, 248, 0.22) !important;
    border-radius: 12px !important;
}}

@keyframes sonarPulse {{
    0%, 100% {{ transform: scale(1); opacity: 0.5; }}
    50% {{ transform: scale(1.04); opacity: 0.88; }}
}}
@keyframes radarSpin {{
    from {{ transform: rotate(0deg); }}
    to {{ transform: rotate(360deg); }}
}}
.sonar-ring {{ animation: sonarPulse 3.2s ease-in-out infinite; }}
.radar-sweep {{ animation: radarSpin 6s linear infinite; }}

@media (prefers-reduced-motion: reduce) {{
    .sonar-ring, .radar-sweep {{ animation: none !important; }}
}}
</style>""",
        unsafe_allow_html=True,
    )
