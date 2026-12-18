from __future__ import annotations

import streamlit as st

from backend.app.config import get_settings
from backend.app.services.llm_client import get_llm_client
from frontend.backend_bridge import update_env_settings


def render_settings() -> None:
    s = get_settings()
    llm_status = get_llm_client().get_status()

    st.markdown(
        """
        <h1 style="margin-bottom:0.2rem;">LLM & Factory Settings</h1>
        <p style="color:#94A3B8;font-size:0.9rem;margin-bottom:1rem;">
          Configure Groq (Primary LLM), Google Gemini (Fallback LLM), embeddings, and retrieval defaults.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if llm_status.get("reachable"):
        st.success(f"**Status:** {llm_status['message']}")
    else:
        st.warning(f"**Status:** {llm_status['message']}")

    with st.form("forgeai_settings_form"):
        c1, c2 = st.columns(2)
        with c1:
            providers = ["groq", "gemini"]
            cur_prov = s.forgeai_llm_provider.lower()
            primary_provider = st.selectbox(
                "Primary LLM Provider",
                options=providers,
                index=providers.index(cur_prov) if cur_prov in providers else 0,
            )
            primary_model = st.text_input(
                "Primary Model",
                value=s.groq_model if primary_provider == "groq" else s.gemini_model,
            )
            embedding_model = st.text_input("Embedding Model", value=s.forgeai_embedding_model)
            sim_threshold = st.number_input(
                "Similarity Threshold",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                value=float(s.forgeai_default_similarity_threshold),
            )

        with c2:
            fb_options = ["gemini", "groq", "none"]
            cur_fb = s.forgeai_fallback_provider.lower()
            fallback_provider = st.selectbox(
                "Fallback LLM Provider",
                options=fb_options,
                index=fb_options.index(cur_fb) if cur_fb in fb_options else 0,
            )
            fallback_model = st.text_input(
                "Fallback Model",
                value=s.gemini_model if fallback_provider == "gemini" else s.groq_model,
            )
            top_k = st.number_input("Default Top-K", min_value=1, max_value=15, value=int(s.forgeai_default_top_k))
            max_iters = st.number_input(
                "Max Optimization Iterations",
                min_value=1,
                max_value=3,
                value=int(s.forgeai_max_optimization_iterations),
            )

        st.caption(
            "API keys (`GROQ_API_KEY`, `GEMINI_API_KEY`) are managed exclusively via server environment variables (`.env`) and are never exposed in the UI."
        )

        submitted = st.form_submit_button("Save Configuration", type="primary")
        if submitted:
            updates: dict[str, object] = {
                "FORGEAI_LLM_PROVIDER": primary_provider,
                "FORGEAI_FALLBACK_PROVIDER": fallback_provider,
                "FORGEAI_EMBEDDING_MODEL": embedding_model,
                "FORGEAI_DEFAULT_TOP_K": top_k,
                "FORGEAI_DEFAULT_SIMILARITY_THRESHOLD": sim_threshold,
                "FORGEAI_MAX_OPTIMIZATION_ITERATIONS": max_iters,
            }
            if primary_provider == "groq":
                updates["GROQ_MODEL"] = primary_model
            else:
                updates["GEMINI_MODEL"] = primary_model

            if fallback_provider == "gemini":
                updates["GEMINI_MODEL"] = fallback_model
            elif fallback_provider == "groq":
                updates["GROQ_MODEL"] = fallback_model

            update_env_settings(updates)
            st.success("Settings saved & applied.")
            st.rerun()
