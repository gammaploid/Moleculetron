"""
Model Inference page for making predictions using the Hybrid AI System
Student: Hassan Almosa (Alia0024)
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add Source directory to path (streamlit_app is inside Source/)
source_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(source_dir))

# Dark theme
st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    h1, h2, h3 { color: #00d4ff !important; }
    [data-testid="stMetricValue"] { color: #00ff88 !important; }
</style>
""", unsafe_allow_html=True)

st.title("Model Inference")
st.markdown("### Predict TAAR1 Activity with Hybrid AI System")

# Initialize system
@st.cache_resource
def load_hybrid_system():
    """Load the hybrid inference system"""
    try:
        from hybrid_inference import HybridInferenceSystem
        system = HybridInferenceSystem()
        return system, None
    except Exception as e:
        return None, str(e)

system, error = load_hybrid_system()

if error:
    st.error(f"Failed to load hybrid system: {error}")
    st.stop()
else:
    st.sidebar.success("Hybrid System: Ready")

# Model info sidebar
st.sidebar.header("System Components")
st.sidebar.markdown("""
**ML Component:**
- MLP Neural Network
- 800 features (fingerprints)
- Architecture: 1024->512->128

**Symbolic Component:**
- SWI-Prolog via PySwip
- Veber, CNS MPO, Pfizer 3/75
- TAAR1 Pharmacophore rules
""")

# Input method
st.header("Compound Input")

input_method = st.radio(
    "Input Method",
    ["SMILES String", "Known Compounds", "Batch Prediction"],
    horizontal=True
)

smiles_to_predict = None

if input_method == "SMILES String":
    smiles_to_predict = st.text_input(
        "Enter SMILES",
        placeholder="NCCc1ccccc1 (Phenethylamine)"
    )

elif input_method == "Known Compounds":
    known_compounds = {
        "Phenethylamine (endogenous TAAR1 agonist)": "NCCc1ccccc1",
        "Tyramine (biogenic amine)": "NCCc1ccc(O)cc1",
        "Dopamine (catecholamine)": "NCCc1ccc(O)c(O)c1",
        "Tryptamine (indole amine)": "NCCc1c[nH]c2ccccc12",
        "Amphetamine (stimulant)": "CC(N)Cc1ccccc1",
        "Methamphetamine": "CNC(C)Cc1ccccc1",
        "Benzene (no pharmacophore)": "c1ccccc1",
        "Aspirin (no basic nitrogen)": "CC(=O)Oc1ccccc1C(=O)O",
        "Ibuprofen (no basic nitrogen)": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    }
    selected = st.selectbox("Select compound", list(known_compounds.keys()))
    smiles_to_predict = known_compounds[selected]
    st.code(f"SMILES: {smiles_to_predict}")

elif input_method == "Batch Prediction":
    uploaded = st.file_uploader("Upload CSV with SMILES column", type=['csv'])
    if uploaded:
        df = pd.read_csv(uploaded)
        smiles_col = None
        for col in ['SMILES', 'smiles', 'canonical_smiles', 'Smiles']:
            if col in df.columns:
                smiles_col = col
                break
        if smiles_col:
            st.success(f"Found {len(df)} compounds")
            st.dataframe(df.head())

            if st.button("Run Batch Prediction"):
                results = []
                progress = st.progress(0)
                for i, row in df.iterrows():
                    try:
                        result = system.predict(row[smiles_col])
                        if result:
                            results.append({
                                'SMILES': row[smiles_col],
                                'pIC50': result.predicted_pic50,
                                'Tier': result.recommendation_tier,
                                'Score': result.compound_score
                            })
                    except:
                        pass
                    progress.progress((i+1)/len(df))

                if results:
                    result_df = pd.DataFrame(results)
                    st.dataframe(result_df)
                    st.download_button("Download Results", result_df.to_csv(index=False), "predictions.csv")
        else:
            st.error("No SMILES column found")

# Run single prediction
if smiles_to_predict and input_method != "Batch Prediction":
    st.markdown("---")

    if st.button("Run Inference", type="primary"):
        # Validate SMILES first
        try:
            from rdkit import Chem
            mol = Chem.MolFromSmiles(smiles_to_predict)
            if mol is None:
                st.error("Invalid SMILES string")
                st.stop()
        except Exception as e:
            st.error(f"SMILES validation error: {e}")
            st.stop()

        # Progress tracking
        progress = st.progress(0)
        status = st.empty()

        # Step 1: Property extraction
        status.text("Step 1/4: Extracting molecular properties...")
        progress.progress(20)

        props = system.extract_properties(smiles_to_predict)

        with st.expander("Step 1: Molecular Properties", expanded=True):
            if props:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("MW", f"{props.molecular_weight:.2f}")
                    st.metric("LogP", f"{props.logp:.2f}")
                with col2:
                    st.metric("TPSA", f"{props.tpsa:.2f}")
                    st.metric("HBD/HBA", f"{props.h_bond_donors}/{props.h_bond_acceptors}")
                with col3:
                    st.metric("Aromatic Rings", props.num_aromatic_rings)
                    st.metric("Basic N", props.num_basic_nitrogens)
            else:
                st.error("Property extraction failed")
                st.stop()

        # Step 2: Feature extraction
        status.text("Step 2/4: Computing fingerprints...")
        progress.progress(40)

        features = system.extract_ml_features(smiles_to_predict)

        with st.expander("Step 2: Feature Extraction"):
            if features is not None:
                st.write(f"**Feature Shape:** {features.shape}")
                st.write(f"**Non-zero:** {np.count_nonzero(features)}")
                st.write(f"**Components:** Morgan (633) + MACCS (167) = 800")

        # Step 3: ML Prediction
        status.text("Step 3/4: Running ML prediction...")
        progress.progress(60)

        result = system.predict(smiles_to_predict)

        with st.expander("Step 3: ML Prediction", expanded=True):
            if result:
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Predicted pIC50", f"{result.predicted_pic50:.3f}")
                    ic50_nm = 10 ** (9 - result.predicted_pic50)
                    st.metric("Predicted IC50", f"{ic50_nm:.2f} nM")
                with col2:
                    st.metric("Activity Class", result.activity_class.upper())
                    if hasattr(result, 'taar1_activity_class'):
                        st.metric("TAAR1 Class", result.taar1_activity_class.upper())

        # Step 4: Symbolic Reasoning
        status.text("Step 4/4: Applying symbolic rules...")
        progress.progress(80)

        with st.expander("Step 4: Symbolic Reasoning (Prolog)", expanded=True):
            # Veber Rules
            veber_pass = props.rotatable_bonds <= 10 and props.tpsa <= 140
            st.write("**Veber Rules:**")
            st.write(f"  RotBonds <= 10: {props.rotatable_bonds} {'[PASS]' if props.rotatable_bonds <= 10 else '[FAIL]'}")
            st.write(f"  TPSA <= 140: {props.tpsa:.1f} {'[PASS]' if props.tpsa <= 140 else '[FAIL]'}")

            # Lipinski
            violations = 0
            if props.molecular_weight > 500: violations += 1
            if props.logp > 5: violations += 1
            if props.h_bond_donors > 5: violations += 1
            if props.h_bond_acceptors > 10: violations += 1
            st.write(f"**Lipinski Violations:** {violations}/4")

            # CNS MPO
            if hasattr(result, 'cns_mpo_score'):
                st.write(f"**CNS MPO Score:** {result.cns_mpo_score:.2f}/5.0")

            # Pharmacophore
            has_pharm = props.num_basic_nitrogens > 0 and props.num_aromatic_rings > 0
            st.write(f"**TAAR1 Pharmacophore:** {'DETECTED' if has_pharm else 'NOT DETECTED'}")
            st.write(f"  - Basic Nitrogen: {props.num_basic_nitrogens}")
            st.write(f"  - Aromatic Rings: {props.num_aromatic_rings}")

            # Pfizer 3/75
            pfizer_safe = props.logp < 3 or props.tpsa > 75
            st.write(f"**Pfizer 3/75:** {'SAFE' if pfizer_safe else 'CAUTION'}")

        progress.progress(100)
        status.text("Inference complete!")

        # Final Recommendation
        st.markdown("---")
        st.header("Final Recommendation")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Compound Score", f"{result.compound_score:.1f}/100")
        with col2:
            st.metric("Tier", result.recommendation_tier)
        with col3:
            st.metric("Confidence", f"{result.confidence*100:.1f}%")

        # Tier visualization
        if "PRIORITY" in result.recommendation_tier:
            st.success(f"**{result.recommendation_tier}** - Strong drug candidate potential")
        elif "DEPRIORITIZE" in result.recommendation_tier:
            st.error(f"**{result.recommendation_tier}** - Significant issues identified")
        else:
            st.warning(f"**{result.recommendation_tier}** - Needs further evaluation")

        # Natural language explanation
        if hasattr(result, 'natural_language_explanation'):
            st.info(result.natural_language_explanation)

        # Generate full report
        if st.button("Generate Full Report"):
            report = system.generate_report(smiles_to_predict)
            st.text_area("Detailed Report", report, height=400)

# Footer
st.markdown("---")
st.caption("TAAR1 Hybrid AI System | Hassan Almosa (Alia0024) | COMP3742")
