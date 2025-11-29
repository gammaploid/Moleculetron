"""
Home page for TAAR1 QSAR Hybrid AI System
Student: Hassan Almosa (Alia0024)
"""

import streamlit as st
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

st.title("TAAR1 Hybrid AI System")
st.markdown("### Molecultron: Hybrid AI for TAAR1 Drug Discovery")

# System Overview
st.markdown("---")
st.header("System Architecture")

st.markdown("""
**Hybrid AI** combining:
1. **MLP Neural Network** - Predicts pChEMBL from Morgan fingerprints (800 features)
2. **Prolog Knowledge Base** - Symbolic reasoning for drug-likeness rules

**Workflow:**
- Input SMILES -> Feature extraction (RDKit) -> MLP prediction -> Prolog rules -> Tiered recommendation
""")

col1, col2 = st.columns(2)

with col1:
    st.subheader("ML Component")
    st.markdown("""
    - MLP: 800 -> 1024 -> 512 -> 128 -> 1
    - Morgan FP (2048) + MACCS (167) pruned to 800
    - Scaffold split evaluation (Bemis-Murcko)
    """)

with col2:
    st.subheader("Symbolic Component")
    st.markdown("""
    - Lipinski Rule of Five
    - Veber Rules (oral bioavailability)
    - CNS MPO Score
    - TAAR1 Pharmacophore (basic N + aromatic)
    """)

# Dataset
st.markdown("---")
st.header("Dataset")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Compounds", "9,565")
with col2:
    st.metric("Features", "800 (pruned)")
with col3:
    st.metric("Sources", "ChEMBL + BindingDB")

# Model Performance
st.markdown("---")
st.header("Model Performance")

st.markdown("""
| Split Method | R² | Notes |
|--------------|-----|-------|
| Scaffold (honest) | 0.29-0.34 | Bemis-Murcko scaffolds |
| Random | 0.64 | Inflated due to data leakage |

**Y-Randomization**: Randomized models achieved R² ~ 0 confirming real signal.
""")

st.info("Scaffold splitting provides realistic generalization estimates for novel chemical series.")

# Footer
st.markdown("---")
st.caption("TAAR1 Hybrid AI System | Hassan Almosa (Alia0024) | COMP3742")
