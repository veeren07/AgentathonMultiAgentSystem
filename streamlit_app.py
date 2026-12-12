"""Entry point for the Adaptive Tech Learning Studio Streamlit app."""

import streamlit as st

from agents.llm import GROQ_MODEL, has_groq_key

st.set_page_config(
    page_icon=":material/school:",
    layout="wide",
)

studio_page = st.Page(
    "app_pages/studio.py",
    title="Learning studio",
    icon=":material/auto_awesome:",
    default=True,
)
architecture_page = st.Page(
    "app_pages/architecture.py",
    title="Multi-agent architecture",
    icon=":material/hub:",
)

navigation = st.navigation([studio_page, architecture_page])

with st.sidebar:
    st.caption("Runtime configuration")
    st.markdown(f"**Model:** `{GROQ_MODEL}`")
    if has_groq_key():
        st.badge("Groq key configured", icon=":material/check_circle:", color="green")
    else:
        st.badge("Groq key missing", icon=":material/warning:", color="orange")
    st.caption("Domain: Learning / Tech Languages & Frameworks")

navigation.run()
