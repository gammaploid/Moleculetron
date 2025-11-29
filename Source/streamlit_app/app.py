"""
TAAR1 QSAR Hybrid AI System - Streamlit Interface
Student: Hassan Almosa (Alia0024)
Course: COMP3742 Artificial Intelligence

A comprehensive explainable AI dashboard for TAAR1 drug discovery combining
machine learning models with logical inference.
"""

import streamlit as st
from pathlib import Path

# Page configuration - MUST be first
st.set_page_config(
    page_title="TAAR1 QSAR Hybrid AI System",
    page_icon="[M]",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark theme CSS
DARK_THEME = """
<style>
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    [data-testid="stSidebar"] {
        background-color: #1a1a2e;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #00d4ff !important;
    }
    [data-testid="stMetricValue"] {
        color: #00ff88 !important;
    }
    .stExpander {
        background-color: #1a1a2e;
        border: 1px solid #333;
    }
    .stButton > button {
        background-color: #00d4ff;
        color: #0e1117;
        border: none;
        font-weight: bold;
    }
    .stButton > button:hover {
        background-color: #00ff88;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #333;
    }
    .recommendation-priority {
        background: linear-gradient(135deg, #1a3a1a 0%, #2a4a2a 100%);
        padding: 1rem;
        border-radius: 10px;
        border: 2px solid #00ff88;
    }
    .recommendation-deprioritize {
        background: linear-gradient(135deg, #3a1a1a 0%, #4a2a2a 100%);
        padding: 1rem;
        border-radius: 10px;
        border: 2px solid #ff4444;
    }
</style>
"""

st.markdown(DARK_THEME, unsafe_allow_html=True)

# Define pages
home_page = st.Page("pages/1_home.py", title="Home", icon=None)
eda_page = st.Page("pages/2_eda.py", title="Exploratory Data Analysis", icon=None)
inference_page = st.Page("pages/3_inference.py", title="Model Inference", icon=None)
explainability_page = st.Page("pages/4_explainability.py", title="Explainability", icon=None)
expert_system_page = st.Page("pages/5_expert_system.py", title="Expert System", icon=None)
results_page = st.Page("pages/6_results.py", title="Results & Metrics", icon=None)
comparison_page = st.Page("pages/7_comparison.py", title="Model Comparison", icon=None)

# Create navigation
pg = st.navigation({
    "Overview": [home_page],
    "Data Analysis": [eda_page],
    "Predictions": [inference_page, explainability_page],
    "Logic System": [expert_system_page],
    "Evaluation": [results_page, comparison_page]
})

# Run the selected page
pg.run()
