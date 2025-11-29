"""
Exploratory Data Analysis page for TAAR1 dataset
Student: Hassan Almosa (Alia0024)
"""

import streamlit as st
import pandas as pd
import numpy as np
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

st.title("Exploratory Data Analysis")
st.markdown("### Comprehensive TAAR1 Dataset Analysis")

# Data loading section
st.header("Data Source")

data_source = st.radio(
    "Select data source",
    ["Local File", "GitHub URL", "ChEMBL API"],
    horizontal=True
)

@st.cache_data
def load_local_data(path):
    """Load data from local file"""
    try:
        if path.endswith('.pkl'):
            return pd.read_pickle(path)
        elif path.endswith('.csv'):
            return pd.read_csv(path)
    except Exception as e:
        st.error(f"Error loading file: {e}")
    return None

@st.cache_data
def load_github_data(url):
    """Load data from GitHub"""
    try:
        if url.endswith('.csv'):
            return pd.read_csv(url)
        elif url.endswith('.pkl'):
            return pd.read_pickle(url)
    except Exception as e:
        st.error(f"Error loading from GitHub: {e}")
    return None

@st.cache_data
def fetch_chembl_data(target_id):
    """Fetch data from ChEMBL API"""
    try:
        from chembl_webresource_client.new_client import new_client
        activity = new_client.activity
        results = activity.filter(
            target_chembl_id=target_id,
            standard_type__in=['IC50', 'Ki', 'EC50'],
            standard_units='nM'
        ).only([
            'molecule_chembl_id', 'canonical_smiles',
            'standard_value', 'standard_type', 'pchembl_value'
        ])
        return pd.DataFrame(list(results))
    except Exception as e:
        st.error(f"ChEMBL API error: {e}")
    return None

data = None

if data_source == "Local File":
    default_path = str(project_root / "Data" / "processed" / "mouse_taar1_final.pkl")
    file_path = st.text_input("File path", value=default_path)

    if st.button("Load Data"):
        with st.spinner("Loading..."):
            data = load_local_data(file_path)
            if data is not None:
                st.session_state['eda_data'] = data
                st.success(f"Loaded {len(data)} rows")

elif data_source == "GitHub URL":
    github_url = st.text_input(
        "GitHub Raw URL",
        placeholder="https://raw.githubusercontent.com/user/repo/main/data.csv"
    )
    if st.button("Fetch from GitHub") and github_url:
        with st.spinner("Fetching..."):
            data = load_github_data(github_url)
            if data is not None:
                st.session_state['eda_data'] = data
                st.success(f"Loaded {len(data)} rows")

elif data_source == "ChEMBL API":
    target = st.selectbox(
        "TAAR1 Target",
        ["CHEMBL4908 (Mouse TAAR1)", "CHEMBL3833 (Rat TAAR1)"]
    )
    target_id = target.split()[0]

    if st.button("Fetch from ChEMBL"):
        with st.spinner("Fetching from ChEMBL API..."):
            data = fetch_chembl_data(target_id)
            if data is not None:
                st.session_state['eda_data'] = data
                st.success(f"Fetched {len(data)} activities")

# Use cached data if available
if 'eda_data' in st.session_state:
    data = st.session_state['eda_data']

# EDA Analysis
if data is not None:
    st.markdown("---")

    # Dataset Overview
    st.header("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Compounds", len(data))
    with col2:
        st.metric("Total Features", len(data.columns))
    with col3:
        st.metric("Missing Values", f"{data.isnull().sum().sum():,}")
    with col4:
        st.metric("Duplicates", data.duplicated().sum())

    # Display sample data
    with st.expander("Sample Data", expanded=True):
        st.dataframe(data.head(20), use_container_width=True)

    # Column information
    with st.expander("Column Information"):
        col_info = []
        for col in data.columns:
            col_info.append({
                'Column': col,
                'Type': str(data[col].dtype),
                'Non-Null': data[col].notna().sum(),
                'Null %': f"{data[col].isna().mean()*100:.1f}%",
                'Unique': data[col].nunique()
            })
        st.dataframe(pd.DataFrame(col_info), use_container_width=True)

    # Activity Distribution
    st.markdown("---")
    st.header("Activity Distribution")

    # Find pChEMBL column
    pchembl_col = None
    for col in ['pChEMBL', 'pchembl_value', 'pIC50']:
        if col in data.columns:
            pchembl_col = col
            break

    if pchembl_col:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Distribution Histogram")
            hist_data = data[pchembl_col].dropna()
            # Create histogram with numeric bins
            hist_counts, bin_edges = np.histogram(hist_data, bins=30)
            bin_centers = [(bin_edges[i] + bin_edges[i+1])/2 for i in range(len(bin_edges)-1)]
            hist_df = pd.DataFrame({'pChEMBL': bin_centers, 'Count': hist_counts})
            st.bar_chart(hist_df.set_index('pChEMBL'))

        with col2:
            st.subheader("Statistics")
            stats = data[pchembl_col].describe()
            for stat_name, value in stats.items():
                st.metric(stat_name.capitalize(), f"{value:.3f}")

        # Activity classes
        st.subheader("Activity Classification")
        def classify_activity(val):
            if pd.isna(val): return "Unknown"
            if val >= 8.0: return "Highly Active (>8)"
            if val >= 6.5: return "Active (6.5-8)"
            if val >= 5.0: return "Moderate (5-6.5)"
            return "Inactive (<5)"

        data['Activity_Class'] = data[pchembl_col].apply(classify_activity)
        class_counts = data['Activity_Class'].value_counts()

        col1, col2 = st.columns(2)
        with col1:
            st.bar_chart(class_counts)
        with col2:
            for cls, count in class_counts.items():
                pct = count / len(data) * 100
                st.metric(cls, f"{count} ({pct:.1f}%)")

    # Molecular Properties
    st.markdown("---")
    st.header("Molecular Properties Analysis")

    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

    if numeric_cols:
        selected_col = st.selectbox("Select property to analyze", numeric_cols)

        if selected_col:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader(f"{selected_col} Distribution")
                hist_data = data[selected_col].dropna()
                # Create histogram with numeric bins
                hist_counts, bin_edges = np.histogram(hist_data, bins=25)
                bin_centers = [(bin_edges[i] + bin_edges[i+1])/2 for i in range(len(bin_edges)-1)]
                hist_df = pd.DataFrame({'Value': bin_centers, 'Count': hist_counts})
                st.bar_chart(hist_df.set_index('Value'))

            with col2:
                st.subheader("Statistics")
                stats = data[selected_col].describe()
                st.dataframe(stats)

    # Correlation Analysis
    st.markdown("---")
    st.header("Correlation Analysis")

    if len(numeric_cols) >= 2:
        # Select features for correlation
        corr_features = st.multiselect(
            "Select features (max 15)",
            numeric_cols,
            default=numeric_cols[:min(8, len(numeric_cols))]
        )

        if len(corr_features) >= 2:
            corr_matrix = data[corr_features].corr()

            st.subheader("Correlation Matrix")
            st.dataframe(corr_matrix.style.background_gradient(cmap='RdBu_r', vmin=-1, vmax=1))

            # High correlations
            threshold = st.slider("Correlation threshold", 0.5, 1.0, 0.7)

            high_corr = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    if abs(corr_matrix.iloc[i, j]) >= threshold:
                        high_corr.append({
                            'Feature 1': corr_matrix.columns[i],
                            'Feature 2': corr_matrix.columns[j],
                            'Correlation': f"{corr_matrix.iloc[i, j]:.3f}"
                        })

            if high_corr:
                st.subheader(f"Correlations >= {threshold}")
                st.dataframe(pd.DataFrame(high_corr), use_container_width=True)

    # SMILES Analysis
    smiles_col = None
    for col in ['SMILES', 'smiles', 'canonical_smiles']:
        if col in data.columns:
            smiles_col = col
            break

    if smiles_col:
        st.markdown("---")
        st.header("Chemical Structure Analysis")

        smiles_lengths = data[smiles_col].str.len()

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Avg SMILES Length", f"{smiles_lengths.mean():.1f}")
            st.metric("Min Length", int(smiles_lengths.min()))
        with col2:
            st.metric("Max Length", int(smiles_lengths.max()))
            st.metric("Median Length", int(smiles_lengths.median()))

    # Export
    st.markdown("---")
    st.header("Export Data")

    col1, col2 = st.columns(2)
    with col1:
        csv = data.to_csv(index=False).encode('utf-8')
        st.download_button("Download CSV", csv, "taar1_data.csv", "text/csv")

    with col2:
        # Summary stats
        summary = data.describe().to_csv().encode('utf-8')
        st.download_button("Download Summary Stats", summary, "taar1_summary.csv", "text/csv")

else:
    st.info("Select a data source and load data to begin analysis")
    st.markdown("""
    **Available data sources:**
    1. **Local File**: Load from your machine (pkl or csv)
    2. **GitHub URL**: Load directly from a GitHub repository
    3. **ChEMBL API**: Fetch fresh TAAR1 data from ChEMBL database
    """)

# Footer
st.markdown("---")
st.caption("TAAR1 Hybrid AI System | Hassan Almosa (Alia0024) | COMP3742")
