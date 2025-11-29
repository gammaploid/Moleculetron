"""
Model Comparison page for side-by-side analysis
Student: Hassan Almosa (Alia0024)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
from pathlib import Path

# Add Source directory to path (streamlit_app is inside Source/)
source_dir = Path(__file__).parent.parent.parent
sys.path.append(str(source_dir))

# Dark theme
st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    h1, h2, h3 { color: #00d4ff !important; }
    [data-testid="stMetricValue"] { color: #00ff88 !important; }
</style>
""", unsafe_allow_html=True)

st.title("Model Comparison")
st.markdown("### Side-by-Side Performance Analysis")

# Load REAL data from experiments (scaffold split unless noted)
@st.cache_data
def load_comparison_data():
    return {
        'XGBoost': {
            'type': 'Gradient Boosting',
            'r2': 0.292,
            'q2_cv': 0.275,
            'rmse': 0.79,
            'split': 'Scaffold',
            'strengths': ['Best test R²', 'Feature importance', 'Regularization'],
            'weaknesses': ['Requires tuning', 'Memory for large datasets']
        },
        'SVR': {
            'type': 'Kernel Method',
            'r2': 0.227,
            'q2_cv': 0.337,
            'rmse': 0.83,
            'split': 'Scaffold',
            'strengths': ['Best CV score (Q²)', 'Robust', 'Kernel flexibility'],
            'weaknesses': ['Lower test R²', 'Slow on large data']
        },
        'Random Forest': {
            'type': 'Ensemble',
            'r2': 0.275,
            'q2_cv': 0.254,
            'rmse': 0.80,
            'split': 'Scaffold',
            'strengths': ['Fast training', 'Feature importance', 'No tuning'],
            'weaknesses': ['High variance', 'Less stable']
        },
        'MLP': {
            'type': 'Neural Network',
            'r2': 0.643,
            'q2_cv': np.nan,
            'rmse': 0.56,
            'split': 'Random (INFLATED)',
            'strengths': ['Higher apparent R²', 'End-to-end learning'],
            'weaknesses': ['Random split inflates performance', 'Data leakage risk']
        },
        'MPNN': {
            'type': 'Graph Neural Network',
            'r2': -0.207,
            'q2_cv': np.nan,
            'rmse': 1.03,
            'split': 'Random',
            'strengths': ['Graph-aware', 'Molecular structure learning'],
            'weaknesses': ['Severe overfitting', 'Negative R²', 'Not suitable for this dataset']
        }
    }

models_data = load_comparison_data()

# Important note
st.warning("""
**Note**: All models use scaffold split (Bemis-Murcko) except where noted.
MLP uses random split - its R² is inflated due to data leakage.
""")

# Model Selection
st.sidebar.header("Select Models to Compare")

available_models = list(models_data.keys())

model1 = st.sidebar.selectbox("Model 1", available_models, index=0)  # XGBoost
model2 = st.sidebar.selectbox("Model 2", available_models, index=1)  # SVR

# Quick comparison
st.header("Quick Comparison")

col1, col2 = st.columns(2)

with col1:
    st.subheader(model1)
    st.write(f"**Type:** {models_data[model1]['type']}")
    st.write(f"**Split:** {models_data[model1]['split']}")
    st.metric("R² Score", f"{models_data[model1]['r2']:.3f}")
    if pd.notna(models_data[model1]['q2_cv']):
        st.metric("Q²-CV", f"{models_data[model1]['q2_cv']:.3f}")
    st.metric("RMSE", f"{models_data[model1]['rmse']:.2f}")

with col2:
    st.subheader(model2)
    st.write(f"**Type:** {models_data[model2]['type']}")
    st.write(f"**Split:** {models_data[model2]['split']}")

    r2_delta = models_data[model2]['r2'] - models_data[model1]['r2']
    st.metric("R² Score", f"{models_data[model2]['r2']:.3f}", delta=f"{r2_delta:+.3f}")

    if pd.notna(models_data[model2]['q2_cv']):
        q2_delta = models_data[model2]['q2_cv'] - models_data[model1].get('q2_cv', 0)
        st.metric("Q²-CV", f"{models_data[model2]['q2_cv']:.3f}",
                 delta=f"{q2_delta:+.3f}" if pd.notna(models_data[model1]['q2_cv']) else None)

    rmse_delta = models_data[model2]['rmse'] - models_data[model1]['rmse']
    st.metric("RMSE", f"{models_data[model2]['rmse']:.2f}", delta=f"{rmse_delta:+.2f}",
             delta_color="inverse")

# Radar Chart
st.markdown("---")
st.header("Multi-Dimensional Comparison")

# Normalize metrics for radar chart
def normalize_metric(value, min_val, max_val, inverse=False):
    """Normalize to 0-1 scale (inverse=True for metrics where lower is better)"""
    if max_val == min_val:
        return 0.5
    norm = (value - min_val) / (max_val - min_val)
    return 1 - norm if inverse else norm

all_r2 = [data['r2'] for data in models_data.values()]
all_rmse = [data['rmse'] for data in models_data.values()]
all_q2 = [data['q2_cv'] for data in models_data.values() if pd.notna(data['q2_cv'])]

model1_scores = {
    'R² Score': normalize_metric(models_data[model1]['r2'], min(all_r2), max(all_r2)),
    'Low RMSE': normalize_metric(models_data[model1]['rmse'], min(all_rmse), max(all_rmse), inverse=True),
    'Q²-CV': normalize_metric(models_data[model1]['q2_cv'], min(all_q2), max(all_q2)) if pd.notna(models_data[model1]['q2_cv']) else 0
}

model2_scores = {
    'R² Score': normalize_metric(models_data[model2]['r2'], min(all_r2), max(all_r2)),
    'Low RMSE': normalize_metric(models_data[model2]['rmse'], min(all_rmse), max(all_rmse), inverse=True),
    'Q²-CV': normalize_metric(models_data[model2]['q2_cv'], min(all_q2), max(all_q2)) if pd.notna(models_data[model2]['q2_cv']) else 0
}

categories = list(model1_scores.keys())

fig = go.Figure()

fig.add_trace(go.Scatterpolar(
    r=list(model1_scores.values()) + [list(model1_scores.values())[0]],
    theta=categories + [categories[0]],
    fill='toself',
    name=model1,
    line_color='#00d4ff'
))

fig.add_trace(go.Scatterpolar(
    r=list(model2_scores.values()) + [list(model2_scores.values())[0]],
    theta=categories + [categories[0]],
    fill='toself',
    name=model2,
    line_color='#ff6b6b'
))

fig.update_layout(
    polar=dict(
        radialaxis=dict(
            visible=True,
            range=[0, 1]
        )
    ),
    showlegend=True,
    title='Normalized Performance Comparison (Higher is Better)',
    height=500
)

st.plotly_chart(fig, use_container_width=True)

# Strengths and Weaknesses
st.markdown("---")
st.header("Strengths and Weaknesses")

col1, col2 = st.columns(2)

with col1:
    st.subheader(f"{model1} Strengths")
    for strength in models_data[model1]['strengths']:
        st.markdown(f"- {strength}")

    st.subheader(f"{model1} Weaknesses")
    for weakness in models_data[model1]['weaknesses']:
        st.markdown(f"- {weakness}")

with col2:
    st.subheader(f"{model2} Strengths")
    for strength in models_data[model2]['strengths']:
        st.markdown(f"- {strength}")

    st.subheader(f"{model2} Weaknesses")
    for weakness in models_data[model2]['weaknesses']:
        st.markdown(f"- {weakness}")

# Performance Comparison
st.markdown("---")
st.header("R² vs RMSE Trade-off")

# Create scatter plot
all_models = []
for name, data in models_data.items():
    all_models.append({
        'Model': name,
        'R² Score': data['r2'],
        'RMSE': data['rmse'],
        'Type': data['type'],
        'Split': data['split']
    })

df = pd.DataFrame(all_models)

fig = px.scatter(
    df,
    x='RMSE',
    y='R² Score',
    color='Split',
    hover_data=['Model', 'Type'],
    title='R² Score vs RMSE (color = split method)',
    text='Model'
)

fig.update_traces(textposition='top center')

st.plotly_chart(fig, use_container_width=True)

st.info("Models in red used random split (inflated). Blue models used scaffold split (realistic).")

# All Models Comparison Table
st.markdown("---")
st.header("Complete Model Comparison")

comparison_table = []
for name, data in models_data.items():
    comparison_table.append({
        'Model': name,
        'Type': data['type'],
        'R² Score': data['r2'],
        'Q²-CV': data['q2_cv'],
        'RMSE': data['rmse'],
        'Split': data['split']
    })

comparison_df = pd.DataFrame(comparison_table)

st.dataframe(
    comparison_df.style.format({
        'R² Score': '{:.3f}',
        'Q²-CV': lambda x: f'{x:.3f}' if pd.notna(x) else 'N/A',
        'RMSE': '{:.2f}'
    }),
    use_container_width=True,
    hide_index=True
)

# Recommendation System
st.markdown("---")
st.header("Model Recommendation")

st.markdown("Based on your use case:")

use_case = st.selectbox(
    "Select your primary use case",
    [
        "Best Test Performance (Scaffold Split)",
        "Best Cross-Validation Robustness",
        "Feature Interpretability",
        "Production Deployment"
    ]
)

recommendations = {
    "Best Test Performance (Scaffold Split)": {
        "model": "XGBoost",
        "reason": "Achieves best test R² = 0.292 on scaffold split",
        "details": "Provides honest generalization to novel scaffolds"
    },
    "Best Cross-Validation Robustness": {
        "model": "SVR",
        "reason": "Best Q²-CV = 0.337 indicating stable predictions",
        "details": "Most robust across different data folds"
    },
    "Feature Interpretability": {
        "model": "XGBoost",
        "reason": "Built-in feature importance + SHAP compatible",
        "details": "Can explain which molecular features drive predictions"
    },
    "Production Deployment": {
        "model": "XGBoost",
        "reason": "Best balance of performance and reliability",
        "details": "Fast inference, well-understood behavior"
    }
}

rec = recommendations[use_case]

st.success(f"""
**Recommended Model: {rec['model']}**

{rec['reason']}

{rec['details']}

**Performance:**
- R² Score: {models_data[rec['model']]['r2']:.3f}
- Q²-CV: {models_data[rec['model']]['q2_cv']:.3f}
- RMSE: {models_data[rec['model']]['rmse']:.2f}
""")

# Key Insight
st.markdown("---")
st.header("Key Insight: Scaffold vs Random Split")

st.markdown("""
The MLP model shows R² = 0.643 with random split, but this is **misleading**.

**Why Random Split Inflates Performance:**
- Similar molecules end up in both train and test sets
- Model memorizes rather than generalizes
- Real-world novel compounds will perform worse

**Scaffold Split (Bemis-Murcko):**
- Chemically distinct scaffolds separated
- Tests true generalization to new chemical series
- More realistic for drug discovery applications

**Our Recommendation:** Use scaffold split metrics (R² ~ 0.29) for realistic expectations.
""")

# Summary
st.markdown("---")
st.header("Summary")

st.markdown("""
| Criterion | Best Model | Value |
|-----------|------------|-------|
| **Test R² (Scaffold)** | XGBoost | 0.292 |
| **Q²-CV (Robustness)** | SVR | 0.337 |
| **Lowest RMSE (Scaffold)** | XGBoost | 0.79 |

**Final Recommendation:** XGBoost with scaffold split provides the most realistic
assessment of model performance for predicting TAAR1 activity on novel compounds.
""")

# Footer
st.markdown("---")
st.caption("TAAR1 Hybrid AI System | Hassan Almosa (Alia0024) | COMP3742")
