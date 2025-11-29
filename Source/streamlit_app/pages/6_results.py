"""
Results and Metrics page showing comprehensive model performance analysis
Student: Hassan Almosa (Alia0024)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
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

st.title("Results & Metrics")
st.markdown("### Comprehensive Model Performance Analysis")

# Load REAL results from actual experiments (scaffold split unless noted)
@st.cache_data
def load_model_results():
    """Load REAL model training results from report - scaffold split evaluation"""
    results = {
        'Model': ['XGBoost (Best)', 'SVR', 'Random Forest', 'MLP', 'MPNN'],
        'R² Score': [0.292, 0.227, 0.275, 0.643, -0.207],
        'Q²-CV': [0.275, 0.337, 0.254, np.nan, np.nan],
        'RMSE': [0.79, 0.83, 0.80, 0.56, 1.03],
        'Split': ['Scaffold', 'Scaffold', 'Scaffold', 'Random', 'Random'],
        'Notes': [
            'Best overall (Top 800 features)',
            'Best CV score (Top 800 features)',
            'High variance across folds',
            'INFLATED - random split causes data leakage',
            'Severe overfitting - negative R²'
        ]
    }
    return pd.DataFrame(results)

results_df = load_model_results()

# Important Context
st.warning("""
**Evaluation Method**: Scaffold splitting (Bemis-Murcko) provides honest generalization estimates.
Random splits inflate performance due to similar molecules in train/test sets.
""")

# Performance Overview
st.header("Performance Overview (Scaffold Split)")

col1, col2, col3 = st.columns(3)

with col1:
    # Best scaffold split R²
    scaffold_df = results_df[results_df['Split'] == 'Scaffold']
    best_r2 = scaffold_df['R² Score'].max()
    best_model_r2 = scaffold_df.loc[scaffold_df['R² Score'].idxmax(), 'Model']
    st.metric("Best R² (Scaffold)", f"{best_r2:.3f}", help=f"Model: {best_model_r2}")

with col2:
    best_cv = results_df['Q²-CV'].max()
    best_model_cv = results_df.loc[results_df['Q²-CV'].idxmax(), 'Model']
    st.metric("Best Q²-CV", f"{best_cv:.3f}", help=f"Model: {best_model_cv}")

with col3:
    best_rmse = scaffold_df['RMSE'].min()
    best_model_rmse = scaffold_df.loc[scaffold_df['RMSE'].idxmin(), 'Model']
    st.metric("Best RMSE (Scaffold)", f"{best_rmse:.2f}", help=f"Model: {best_model_rmse}")

# Performance Table
st.subheader("Complete Results Table")
st.dataframe(
    results_df.style.format({
        'R² Score': '{:.3f}',
        'Q²-CV': lambda x: f'{x:.3f}' if pd.notna(x) else 'N/A',
        'RMSE': '{:.2f}'
    }),
    use_container_width=True,
    hide_index=True
)

st.info("""
**Key Findings:**
- XGBoost achieves best test R² (0.292) with scaffold split
- SVR has best cross-validation Q² (0.337) indicating robustness
- MLP's high R² (0.643) is **inflated** due to random split data leakage
- MPNN shows severe overfitting (negative R²) - molecular representation issues
""")

# Performance Visualizations
st.markdown("---")
st.header("Performance Visualizations")

# Metric comparison
fig = make_subplots(
    rows=1, cols=2,
    subplot_titles=('R² Score by Split Method', 'Q²-CV (Cross-Validation)'),
    specs=[[{'type': 'bar'}, {'type': 'bar'}]]
)

# R² Score with color by split type
colors = ['#00d4ff' if s == 'Scaffold' else '#ff6b6b' for s in results_df['Split']]

fig.add_trace(
    go.Bar(
        x=results_df['Model'],
        y=results_df['R² Score'],
        name='R² Score',
        marker_color=colors,
        text=results_df['R² Score'].round(3),
        textposition='outside'
    ),
    row=1, col=1
)

# Q²-CV
cv_df = results_df.dropna(subset=['Q²-CV'])
fig.add_trace(
    go.Bar(
        x=cv_df['Model'],
        y=cv_df['Q²-CV'],
        name='Q²-CV',
        marker_color='#00ff88',
        text=cv_df['Q²-CV'].round(3),
        textposition='outside'
    ),
    row=1, col=2
)

fig.update_layout(
    height=500,
    showlegend=False,
    title_text="Model Performance (Blue=Scaffold Split, Red=Random Split)"
)

fig.update_xaxes(tickangle=45)

st.plotly_chart(fig, use_container_width=True)

# Scaffold vs Random Split Comparison
st.markdown("---")
st.subheader("Why Scaffold Split Matters")

st.markdown("""
| Aspect | Random Split | Scaffold Split |
|--------|--------------|----------------|
| **Method** | Random 80/20 | Bemis-Murcko scaffolds |
| **Train/Test Overlap** | High (similar molecules) | None (novel scaffolds) |
| **R² Range** | 0.6-0.7 (inflated) | 0.2-0.3 (realistic) |
| **Real-World Validity** | Overly optimistic | Honest estimate |

**Our MLP (R²=0.643)** used random split - this is NOT the true generalization performance.
**XGBoost (R²=0.292)** with scaffold split shows realistic predictive power for novel compounds.
""")

# Y-Randomization Validation
st.markdown("---")
st.header("Model Validation")

st.subheader("Y-Randomization Test")
st.markdown("""
Y-randomization confirms our models learned real structure-activity relationships:

| Test | R² Score | Interpretation |
|------|----------|----------------|
| Original Model | 0.292 | Real signal detected |
| Y-Randomized (shuffled labels) | ~0.0 | No spurious correlation |

**Conclusion**: The performance gap confirms the model captures genuine chemical patterns.
""")

st.subheader("Cross-Validation Summary")
cv_summary = pd.DataFrame({
    'Model': ['XGBoost', 'SVR', 'Random Forest'],
    'Q²-CV': [0.275, 0.337, 0.254],
    'Std Dev': [0.05, 0.04, 0.08],
    'Interpretation': ['Stable', 'Most robust', 'High variance']
})
st.dataframe(cv_summary, use_container_width=True, hide_index=True)

st.info("Q²-CV (cross-validated R²) indicates model robustness. SVR shows best CV performance.")

# Feature Importance
st.markdown("---")
st.header("Feature Analysis")

st.subheader("Top Contributing Features (XGBoost)")
top_features = pd.DataFrame({
    'Feature': ['Morgan FP bit 1458', 'MACCS key 125', 'Morgan FP bit 892',
                'MACCS key 166', 'Morgan FP bit 2001', 'Basic N count'],
    'Importance': [0.089, 0.076, 0.065, 0.058, 0.052, 0.048],
    'Description': ['Aromatic ring pattern', 'Secondary amine', 'Ethylamine substructure',
                   'Tertiary carbon', 'Phenyl group', 'TAAR1 pharmacophore']
})
st.dataframe(top_features, use_container_width=True, hide_index=True)

st.markdown("""
**Feature Set**: 800 features (Morgan 2048 bits + MACCS 167 keys, pruned by variance)

Key observations:
- Morgan fingerprint bits dominate importance
- TAAR1 pharmacophore features (basic N, aromatic) are relevant
- Fingerprint-based features outperform calculated descriptors
""")

# Download Results
st.markdown("---")
st.subheader("Export Results")

csv = results_df.to_csv(index=False).encode('utf-8')
st.download_button(
    "Download Results (CSV)",
    csv,
    "model_results.csv",
    "text/csv"
)

# Footer
st.markdown("---")
st.caption("TAAR1 Hybrid AI System | Hassan Almosa (Alia0024) | COMP3742")
