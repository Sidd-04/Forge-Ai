from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="FORGEAI — Intelligent Agent Factory",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

from frontend.components import render_left_sidebar
from frontend.pages.agent_console import render_agent_console
from frontend.pages.agent_fleet import render_agent_fleet
from frontend.pages.dashboard import render_dashboard
from frontend.pages.deep_scan import render_deep_scan
from frontend.pages.mission_control import render_mission_control
from frontend.pages.mission_debrief import render_mission_debrief
from frontend.pages.run_history import render_run_history
from frontend.pages.settings_page import render_settings
from frontend.pages.studio import render_studio
from frontend.styles import inject_marine_css

inject_marine_css()
page = render_left_sidebar()

PAGE_DISPATCH = {
    "Dashboard": render_dashboard,
    "Agent Studio": render_studio,
    "Mission Control": render_mission_control,
    "DeepScan Lab": render_deep_scan,
    "Agent Fleet": render_agent_fleet,
    "Agent Console": render_agent_console,
    "Mission Debrief": render_mission_debrief,
    "Run History": render_run_history,
    "Settings": render_settings,
}

PAGE_DISPATCH.get(page, render_dashboard)()
