"""
Expert System page showing Prolog-based logical inference and rule visualization
Student: Hassan Almosa (Alia0024)
"""

import streamlit as st
import pandas as pd
import numpy as np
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

st.title("Expert System Logic")
st.markdown("### Prolog-Based Knowledge Inference for Drug Discovery")

# Introduction
st.header("Why Expert Systems?")

st.markdown("""
Expert systems complement machine learning by encoding domain knowledge as logical rules.
For TAAR1 drug discovery, this includes:

- **Pharmacophore Requirements**: Structural features required for TAAR1 binding
- **ADMET Filters**: Absorption, Distribution, Metabolism, Excretion, Toxicity criteria
- **Drug-Likeness**: Lipinski's Rule of Five and other medicinal chemistry principles
- **Safety Rules**: Toxicophore detection and structural alerts
""")

# Knowledge Base Overview
st.markdown("---")
st.header("Knowledge Base Structure")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Facts (Molecular Properties)")
    st.code("""
% Example facts for phenethylamine
has_basic_nitrogen(phenethylamine).
has_aromatic_ring(phenethylamine).
nitrogen_aromatic_distance(phenethylamine, 2.1).
molecular_weight(phenethylamine, 121.18).
logp(phenethylamine, 1.41).
h_bond_donors(phenethylamine, 1).
h_bond_acceptors(phenethylamine, 1).
    """, language="prolog")

with col2:
    st.subheader("Rules (Domain Knowledge)")
    st.code("""
% TAAR1 pharmacophore rule
taar1_pharmacophore(Compound) :-
    has_basic_nitrogen(Compound),
    has_aromatic_ring(Compound),
    nitrogen_aromatic_distance(Compound, Dist),
    Dist >= 2.0,
    Dist =< 4.0.

% Lipinski's Rule of Five
lipinski_compliant(Compound) :-
    molecular_weight(Compound, MW), MW =< 500,
    logp(Compound, LogP), LogP =< 5,
    h_bond_donors(Compound, HBD), HBD =< 5,
    h_bond_acceptors(Compound, HBA), HBA =< 10.
    """, language="prolog")

# Rule Categories
st.markdown("---")
st.header("Rule Categories")

tab1, tab2, tab3, tab4 = st.tabs([
    "Pharmacophore Rules",
    "ADMET Filters",
    "Drug-Likeness",
    "Safety Alerts"
])

with tab1:
    st.subheader("TAAR1 Pharmacophore Requirements")

    st.markdown("""
    Based on known TAAR1 agonists (phenethylamine, tyramine, tryptamine):

    **Primary Requirements:**
    1. Basic nitrogen (primary or secondary amine, pKa > 9)
    2. Aromatic ring system (benzene, indole, etc.)
    3. Nitrogen-aromatic distance: 2-4 Angstroms
    4. Aliphatic chain connecting nitrogen to aromatic

    **Optional Enhancements:**
    - Hydroxyl group on aromatic ring (para position)
    - Additional aromatic rings (indole vs benzene)
    - Methyl substitutions on nitrogen
    """)

    # Visualize pharmacophore match
    st.code("""
% Core pharmacophore rule
taar1_core_pharmacophore(Compound) :-
    has_basic_nitrogen(Compound),
    nitrogen_pka(Compound, PKa),
    PKa > 9.0,
    has_aromatic_ring(Compound),
    nitrogen_aromatic_distance(Compound, Dist),
    Dist >= 2.0,
    Dist =< 4.0.

% Enhanced pharmacophore (better binding)
taar1_enhanced_pharmacophore(Compound) :-
    taar1_core_pharmacophore(Compound),
    has_para_hydroxyl(Compound).
    """, language="prolog")

with tab2:
    st.subheader("ADMET Filtering Rules")

    st.markdown("""
    **Absorption:**
    - Oral bioavailability > 30%
    - Intestinal absorption > 60%
    - Caco-2 permeability > 1e-6 cm/s

    **Distribution:**
    - Blood-brain barrier penetration (required for CNS drugs)
    - Plasma protein binding < 90%
    - Volume of distribution appropriate for target

    **Metabolism:**
    - CYP450 inhibition prediction
    - Metabolic stability assessment
    - Phase I/II metabolism sites

    **Excretion:**
    - Renal clearance prediction
    - Half-life estimation
    - Appropriate clearance rate

    **Toxicity:**
    - hERG channel inhibition < 10 µM
    - No structural alerts (Brenk, PAINS)
    - Ames test prediction: non-mutagenic
    """)

    st.code("""
% BBB penetration (CNS drugs)
crosses_bbb(Compound) :-
    molecular_weight(Compound, MW), MW =< 450,
    logp(Compound, LogP), LogP >= 1.0, LogP =< 5.0,
    tpsa(Compound, TPSA), TPSA =< 90,
    h_bond_donors(Compound, HBD), HBD =< 3.

% hERG safety
herg_safe(Compound) :-
    herg_ic50(Compound, IC50),
    IC50 > 10.0.  % > 10 µM considered safe

% No toxic substructures
no_toxicophores(Compound) :-
    \+ has_nitro_aromatic(Compound),
    \+ has_michael_acceptor(Compound),
    \+ has_epoxide(Compound),
    \+ has_quinone(Compound).
    """, language="prolog")

with tab3:
    st.subheader("Drug-Likeness Rules")

    st.markdown("""
    **Lipinski's Rule of Five:**
    - Molecular weight ≤ 500 Da
    - LogP ≤ 5
    - H-bond donors ≤ 5
    - H-bond acceptors ≤ 10

    **Veber's Rules (Oral Bioavailability):**
    - Rotatable bonds ≤ 10
    - TPSA ≤ 140 Ų

    **Ghose Filter:**
    - LogP: -0.4 to 5.6
    - Molecular weight: 160 to 480 Da
    - Atom count: 20 to 70
    - Molar refractivity: 40 to 130

    **CNS MPO Score (for CNS drugs):**
    - Optimized ranges for brain penetration
    - Considers LogP, LogD, MW, TPSA, HBD, pKa
    """)

    st.code("""
% Lipinski's Rule of Five
lipinski_ro5(Compound) :-
    molecular_weight(Compound, MW), MW =< 500,
    logp(Compound, LogP), LogP =< 5,
    h_bond_donors(Compound, HBD), HBD =< 5,
    h_bond_acceptors(Compound, HBA), HBA =< 10.

% Veber's rules for oral bioavailability
veber_compliant(Compound) :-
    rotatable_bonds(Compound, RB), RB =< 10,
    tpsa(Compound, TPSA), TPSA =< 140.

% Combined drug-likeness
drug_like(Compound) :-
    lipinski_ro5(Compound),
    veber_compliant(Compound),
    no_toxicophores(Compound).
    """, language="prolog")

with tab4:
    st.subheader("Structural Safety Alerts")

    st.markdown("""
    **Brenk Filters (Medicinal Chemistry Alerts):**
    - Reactive functional groups
    - Promiscuous binders
    - Metabolic liabilities
    - Toxicophores

    **PAINS (Pan-Assay Interference Compounds):**
    - False positives in HTS
    - Non-specific binders
    - Assay artifacts

    **Toxicophore Detection:**
    - Mutagenic substructures
    - Genotoxic groups
    - Hepatotoxic moieties
    - Cardiotoxic features
    """)

    # Show common structural alerts
    alerts_data = pd.DataFrame({
        'Alert Type': [
            'Nitro-aromatic', 'Michael Acceptor', 'Epoxide',
            'Quinone', 'Hydrazine', 'Acyl Halide',
            'Azo Compound', 'Aldehyde', 'Alkyl Halide'
        ],
        'Risk': ['High', 'High', 'High', 'Medium', 'High',
                'High', 'Medium', 'Medium', 'Medium'],
        'Reason': [
            'Mutagenic', 'Reactive, Covalent binding', 'Genotoxic',
            'Redox cycling', 'Hepatotoxic', 'Very reactive',
            'Azo reduction', 'Reactive', 'Alkylating agent'
        ]
    })

    st.dataframe(alerts_data, use_container_width=True, hide_index=True)

# Decision Tree Visualization
st.markdown("---")
st.header("Decision Flow Visualization")

st.markdown("The expert system evaluates compounds through a hierarchical decision tree:")

# Create decision tree diagram using plotly
fig = go.Figure()

# Define decision tree structure
nodes = {
    'input': {'text': 'Query Compound', 'x': 0.5, 'y': 1.0, 'color': 'lightblue'},
    'pharmacophore': {'text': 'TAAR1 Pharmacophore?', 'x': 0.5, 'y': 0.85, 'color': 'lightgreen'},
    'lipinski': {'text': 'Lipinski Compliant?', 'x': 0.5, 'y': 0.70, 'color': 'lightgreen'},
    'bbb': {'text': 'Crosses BBB?', 'x': 0.5, 'y': 0.55, 'color': 'lightgreen'},
    'safety': {'text': 'Safety Checks?', 'x': 0.5, 'y': 0.40, 'color': 'lightgreen'},
    'accept': {'text': 'ACCEPT - Candidate Drug', 'x': 0.5, 'y': 0.20, 'color': 'green'},
    'reject1': {'text': 'REJECT - No Pharmacophore', 'x': 0.15, 'y': 0.70, 'color': 'red'},
    'reject2': {'text': 'REJECT - Poor Drug-Likeness', 'x': 0.25, 'y': 0.55, 'color': 'red'},
    'reject3': {'text': 'REJECT - Poor BBB', 'x': 0.35, 'y': 0.40, 'color': 'red'},
    'reject4': {'text': 'REJECT - Safety Concerns', 'x': 0.75, 'y': 0.20, 'color': 'red'}
}

# Add nodes
for node_id, node in nodes.items():
    fig.add_trace(go.Scatter(
        x=[node['x']],
        y=[node['y']],
        mode='markers+text',
        marker=dict(size=40, color=node['color'], line=dict(width=2, color='black')),
        text=[node['text']],
        textposition='middle center',
        textfont=dict(size=10),
        showlegend=False,
        hoverinfo='text',
        hovertext=node['text']
    ))

# Add edges (connections)
edges = [
    ('input', 'pharmacophore'),
    ('pharmacophore', 'lipinski'),
    ('pharmacophore', 'reject1'),
    ('lipinski', 'bbb'),
    ('lipinski', 'reject2'),
    ('bbb', 'safety'),
    ('bbb', 'reject3'),
    ('safety', 'accept'),
    ('safety', 'reject4')
]

for start, end in edges:
    fig.add_trace(go.Scatter(
        x=[nodes[start]['x'], nodes[end]['x']],
        y=[nodes[start]['y'], nodes[end]['y']],
        mode='lines',
        line=dict(width=2, color='gray'),
        showlegend=False,
        hoverinfo='none'
    ))

fig.update_layout(
    title='Expert System Decision Flow',
    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    height=600,
    plot_bgcolor='white'
)

st.plotly_chart(fig, use_container_width=True)

# Interactive Rule Testing
st.markdown("---")
st.header("Interactive Rule Testing")

st.markdown("Test the expert system with custom molecular properties:")

col1, col2 = st.columns(2)

with col1:
    has_basic_n = st.checkbox("Has Basic Nitrogen (pKa > 9)", value=True)
    has_aromatic = st.checkbox("Has Aromatic Ring", value=True)
    n_aromatic_dist = st.slider("Nitrogen-Aromatic Distance (Å)", 0.0, 10.0, 2.5, 0.1)
    mw = st.number_input("Molecular Weight (Da)", value=200.0, min_value=0.0, max_value=1000.0)
    logp = st.number_input("LogP", value=2.0, min_value=-5.0, max_value=10.0)

with col2:
    hbd = st.number_input("H-Bond Donors", value=1, min_value=0, max_value=20)
    hba = st.number_input("H-Bond Acceptors", value=2, min_value=0, max_value=20)
    tpsa = st.number_input("TPSA (Ų)", value=40.0, min_value=0.0, max_value=300.0)
    rotatable = st.number_input("Rotatable Bonds", value=3, min_value=0, max_value=30)
    no_alerts = st.checkbox("No Structural Alerts", value=True)

if st.button("Evaluate Compound", type="primary"):
    st.subheader("Evaluation Results")

    # Pharmacophore check
    pharmacophore_pass = (has_basic_n and has_aromatic and
                         2.0 <= n_aromatic_dist <= 4.0)

    # Lipinski check
    lipinski_pass = (mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10)

    # Veber check
    veber_pass = (rotatable <= 10 and tpsa <= 140)

    # BBB check
    bbb_pass = (mw <= 450 and 1.0 <= logp <= 5.0 and tpsa <= 90 and hbd <= 3)

    # Safety check
    safety_pass = no_alerts

    # Overall assessment
    results = {
        'Check': ['TAAR1 Pharmacophore', 'Lipinski Rule of Five', 'Veber Rules',
                 'BBB Penetration', 'Safety Alerts'],
        'Status': [
            'PASS' if pharmacophore_pass else 'FAIL',
            'PASS' if lipinski_pass else 'FAIL',
            'PASS' if veber_pass else 'FAIL',
            'PASS' if bbb_pass else 'FAIL',
            'PASS' if safety_pass else 'FAIL'
        ],
        'Details': [
            f"Basic N: {has_basic_n}, Aromatic: {has_aromatic}, Dist: {n_aromatic_dist:.1f}Å",
            f"MW: {mw:.0f}, LogP: {logp:.1f}, HBD: {hbd}, HBA: {hba}",
            f"Rotatable: {rotatable}, TPSA: {tpsa:.0f}",
            f"MW: {mw:.0f}, LogP: {logp:.1f}, TPSA: {tpsa:.0f}, HBD: {hbd}",
            "No structural alerts" if no_alerts else "Structural alerts detected"
        ]
    }

    results_df = pd.DataFrame(results)

    # Style the dataframe
    def highlight_status(val):
        color = 'lightgreen' if val == 'PASS' else 'lightcoral'
        return f'background-color: {color}'

    styled_df = results_df.style.applymap(highlight_status, subset=['Status'])
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    # Final decision
    st.markdown("---")
    all_pass = all([pharmacophore_pass, lipinski_pass, veber_pass, bbb_pass, safety_pass])

    if all_pass:
        st.success("""
        **FINAL DECISION: ACCEPT**

        This compound passes all expert system checks and is a viable candidate for TAAR1 drug development.
        Recommended for further experimental validation.
        """)
    else:
        failed_checks = [results['Check'][i] for i, status in enumerate(results['Status']) if status == 'FAIL']

        st.error(f"""
        **FINAL DECISION: REJECT**

        Failed checks: {', '.join(failed_checks)}

        This compound does not meet all criteria for TAAR1 drug development.
        Consider structural modifications or deprioritize this candidate.
        """)

# Prolog Integration
st.markdown("---")
st.header("Prolog Integration")

st.markdown("""
The expert system uses **PySWIP** to interface between Python and SWI-Prolog:

```python
from pyswip import Prolog

# Load knowledge base
prolog = Prolog()
prolog.consult("knowledge_base/taar1_rules.pl")

# Query if compound matches pharmacophore
result = list(prolog.query(f"taar1_pharmacophore({compound_id})"))

# Get all failing rules
failures = list(prolog.query(f"failed_rule({compound_id}, Rule)"))
```

This allows combining symbolic reasoning (Prolog) with statistical learning (ML models).
""")

st.info("""
**Note:** For production deployment, ensure SWI-Prolog is installed and the knowledge base
files are available in the Prolog/ directory.
""")

# Footer
st.markdown("---")
st.caption("TAAR1 Hybrid AI System | Hassan Almosa (Alia0024) | COMP3742")
