import os
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import altair as alt


# --------------------------------
# PAGE CONFIGURATION & SHARE URL
# --------------------------------

st.set_page_config(
    page_title="StrokeRisk AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

SHARE_URL = (
    os.getenv("APP_SHARE_URL")
    or (st.secrets["APP_SHARE_URL"] if "APP_SHARE_URL" in st.secrets else "")
    or ""
)


# --------------------------------
# SESSION STATE
# --------------------------------

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "patient_data" not in st.session_state:
    st.session_state.patient_data = None

if "scroll_to_results" not in st.session_state:
    st.session_state.scroll_to_results = False

if "close_sidebar_requested" not in st.session_state:
    st.session_state.close_sidebar_requested = False


def request_sidebar_close():
    st.session_state.close_sidebar_requested = True


# --------------------------------
# LIGHT TEAL THEME & STYLES
# --------------------------------

st.markdown("""
<style>

/* Hide top-right toolbar & menu while keeping sidebar toggle accessible */
[data-testid="stToolbarActions"],
[data-testid="stMainMenu"],
.stDeployButton {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

/* Main page background */
.stApp {
    background: linear-gradient(125deg, #F3FAF8, #E7F4F1, #F7FAF9, #EAF5F2) !important;
    background-size: 300% 300% !important;
    animation: tealBackground 22s ease infinite;
    color: #183B36 !important;
}

@keyframes tealBackground {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Typography */
.stApp, .stApp p, .stApp li, .stApp label,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stMetricLabel"],
.stApp [data-testid="stMetricDelta"] {
