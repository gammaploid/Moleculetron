# TAAR1 QSAR Hybrid AI System

A machine learning system for predicting TAAR1 (Trace Amine-Associated Receptor 1) ligand binding affinities using cheminformatics and multi-source bioactivity data for neuropsychiatric drug discovery.

## Project Overview

TAAR1 is a G-protein coupled receptor (GPCR) involved in neuropsychiatric disorders, metabolic regulation, and addiction pathways. This project develops a QSAR model to predict TAAR1 binding affinities and prioritize drug candidates.

### Dataset

**Sources:**
- ChEMBL (Mouse: ~4,974 compounds, Rat: ~4,487 compounds)  
- BindingDB (~4,880 compounds)

**Total:** ~9,000+ compounds after integration and deduplication

### Technologies

- Python, RDKit, Pandas, NumPy
- Scikit-learn, XGBoost
- Jupyter Lab
- ChEMBL Web Services API

---

## Installation

### Prerequisites

- **Python**: 3.9 or higher
- **Conda** (recommended): For managing RDKit dependencies
- **Internet connection**: For ChEMBL/BindingDB data fetching and API calls

### Step 1: Clone Repository

```bash
git clone https://github.com/yourusername/TAAR1_QSAR_Project.git
cd TAAR1_QSAR_Project
```

### Step 2: Create Environment

**Option A: Using Conda (Recommended)**
```bash
conda create -n taar1_qsar python=3.9
conda activate taar1_qsar
conda install -c conda-forge rdkit
pip install -r Source/requirements.txt
```

**Option B: Using pip + system RDKit**
```bash
python -m venv venv_taar1_qsar
source venv_taar1_qsar/bin/activate  # On Windows: venv_taar1_qsar\Scripts\activate
pip install -r Source/requirements.txt
```

### Step 3: Validate Installation

```bash
python setup_environment.py
```

**Expected output**:
```
✅ Python version: 3.9.x
✅ RDKit: 2023.09.x
✅ Pandas: 2.x.x
✅ NumPy: 1.x.x
✅ All dependencies validated!
```

### Step 4: Verify RDKit

```bash
python -c "import rdkit; from rdkit import Chem; print(f'RDKit {rdkit.__version__} installed successfully')"
```

---

## Quick Start

### Option 1: Full Pipeline Execution (Recommended for First-Time Users)

Execute notebooks in order:

```bash
cd Notebooks/
jupyter lab
```

**Sequential execution**:
1. **01_data_acquisition.ipynb**: Load and standardize datasets
2. **02_data_exploration.ipynb**: Explore data distributions and quality
3. **03_dataset_restructuring.ipynb**: Clean, filter, and deduplicate compounds
4. **04_feature_engineering_3d.ipynb**: Calculate molecular descriptors

**Time estimate**: 2-4 hours (depending on API speeds)

## Future Development

### Phase 2: Machine Learning Models
- Baseline models (Random Forest, XGBoost, SVM)
- Deep learning architectures
- Graph neural networks for molecular property prediction
- Hyperparameter optimization and ensemble methods

### Phase 3: Logic Integration & Deployment
- Prolog knowledge base for TAAR1 pharmacophore rules
- Hybrid AI system combining ML predictions with logic-based validation
- Web interface for compound screening
- Model deployment and API development

### Option 2: Pre-processed Data Start

If you have cached data in `Data/processed/`:

```bash
cd Notebooks/
jupyter lab 03b_feature_engineering.ipynb
```

Skip data acquisition and preprocessing, start directly with feature engineering.

### Option 3: Modeling Only

If you have feature-engineered datasets:

```bash
cd Notebooks/
jupyter lab 04_baseline_models.ipynb
```

Start directly with model training.

---

## Data Pipeline

### Complete 10-Phase Pipeline

The data processing pipeline consists of 10 sequential phases implemented across notebooks:

#### **Notebook: 02_data_acquisition.ipynb**
- **Purpose**: Fetch raw data from ChEMBL and BindingDB APIs

**Outputs**:
- `Data/raw/chembl_taar1_mouse.csv`
- `Data/raw/chembl_taar1_rat.csv`
- `Data/raw/bindingdb_taar1_mouse.csv`

---

#### **Notebook: 03_data_preprocessing_integrated.ipynb**

**PHASE 1: Data Loading**
- Load CSV files from `Data/raw/`
- Standardize column names across sources
- Log dataset statistics

**PHASE 2: Initial Data Cleaning**
- Remove duplicates (by original database IDs)
- Handle missing SMILES
- Remove invalid entries

**PHASE 3: Data Filtering**

**Task 3.1: Filter Missing/Invalid Standard Values**
```python
def filter_missing_values(df):
    """Remove rows with missing Standard Value or Unit fields."""
```

**Task 3.2: Filter Measurement Types** ⚠️ **CRITICAL FIX**
```python
def filter_measurement_types(df):
    """Keep only binding/functional measurements (Ki, IC50, Kd, EC50, Emax).
    Remove kinetic measurements (k_off, kon) to prevent empty Standard Values."""
```

**Task 3.3: Filter Exact Value Relations**
```python
def filter_exact_values(df):
    """Keep only exact measurements (relation = '=').
    Remove inequalities (>, <, >=, <=) for regression modeling."""
```

**Task 3.4: Filter Valid Units**
```python
def filter_valid_units(df):
    """Keep only nM units (convertible to pActivity)."""
```

**Task 3.5: Filter pActivity Range**
```python
def filter_pactivity_range(df):
    """Keep compounds with pActivity 4-11 (avoid extreme outliers)."""
```

**Outputs**:
- `Data/cache/chembl_mouse_filtered.pkl`
- `Data/cache/chembl_rat_filtered.pkl`
- `Data/cache/bindingdb_mouse_filtered.pkl`

---

#### **Notebook: 03b_feature_engineering.ipynb**

**PHASE 4: SMILES Canonicalization (RDKit)**
- Parse SMILES with RDKit `Chem.MolFromSmiles()`
- Generate canonical SMILES
- Calculate InChIKey (universal identifier)
- Flag invalid SMILES

**PHASE 4.5: Validation (ChEMBL Utils API) - OPTIONAL**
- Validate RDKit results against ChEMBL Utils (sample of 50-100 compounds)
- Expected: >99% InChIKey match
- Rescue failed SMILES using ChEMBL Utils
- **Files**: See `Docs/CHEMBL_UTILS_INTEGRATION.md`

**PHASE 5: Dataset Combination**
- Merge ChEMBL and BindingDB datasets
- Deduplicate by InChIKey
- Separate by species (Mouse, Rat)

**PHASE 5.5: Cross-Database Linking (UniChem API) - OPTIONAL**
- Verify compound identity across sources
- Enrich with external IDs (PubChem, DrugBank)
- Track compound provenance
- **Files**: See `Docs/UNICHEM_INTEGRATION.md`

**PHASE 6: Replicate Aggregation**
- Group by: (InChIKey, Species, Measurement_Type)
- Calculate: median pActivity, std, count
- Flag confidence: std < 0.5 (high), std < 1.0 (medium)

**PHASE 7: Final SMILES Re-canonicalization**
- Re-validate all SMILES after aggregation
- Ensure consistency

**PHASE 8: Molecular Descriptor Computation**
- **RDKit descriptors**: 200+ molecular properties
- **Mordred descriptors**: Comprehensive descriptor set
- **Pharmacophore features**: Basic nitrogen count, aromatic rings

**PHASE 9: Fingerprint Generation**
- Morgan fingerprints (radius=2, 2048 bits)
- MACCS keys (166 structural features)
- Atom pairs
- Topological torsions

**PHASE 10: Export**
- `Data/processed/mouse_binding_unified.csv`
- `Data/processed/rat_binding_unified.csv`
- `Data/processed/mouse_descriptors.pkl`
- `Data/processed/mouse_fingerprints.pkl`

---

## API Integrations

### 1. UniChem API

**Purpose**: Link compounds across databases using InChIKey.

**Documentation**: `Docs/UNICHEM_INTEGRATION.md`

**Key Functions**:

```python
from unichem_api import (
    get_cross_references,
    check_compound_overlap,
    enrich_dataframe_with_xrefs
)

# Get cross-references for a compound
xrefs = get_cross_references('BSYNRYMUTXBXSQ-UHFFFAOYSA-N', ['chembl', 'pubchem'])
# Returns: {'chembl': 'CHEMBL1234', 'pubchem': '12345678'}

# Check overlap between datasets
stats = check_compound_overlap(chembl_mouse, bindingdb_mouse, inchikey_col='inchikey_final')
print(f"Overlap: {stats['overlap_count']} compounds ({stats['overlap_pct_chembl']:.1f}%)")

# Enrich with external IDs
df_enriched = enrich_dataframe_with_xrefs(df, target_databases=['chembl', 'pubchem', 'drugbank'])
```

**Supported Databases** (40+):
- ChEMBL (1)
- PubChem (22)
- BindingDB (31)
- DrugBank (2)
- ChEBI (7)
- KEGG (6)
- ZINC (9)
- HMDB (18)

**Performance**:
- ~200ms per compound
- Rate limiting: 0.5s per 100 compounds
- Retry logic: 3 attempts

**Use Cases**:
1. Verify ChEMBL-BindingDB compound identity
2. Enrich datasets with external database IDs
3. Track compound provenance for citations

---

### 2. ChEMBL Utils API

**Purpose**: Validate RDKit canonicalization using ChEMBL's official pipeline.

**Documentation**: `Docs/CHEMBL_UTILS_INTEGRATION.md`

**Key Functions**:

```python
from chembl_utils_api import (
    standardize_smiles,
    validate_dataframe_canonicalization,
    fix_problematic_smiles
)

# Standardize a single SMILES
result = standardize_smiles('CC(=O)OC1=CC=CC=C1C(=O)O')
print(result['canonical_smiles'])  # CC(=O)Oc1ccccc1C(=O)O
print(result['inchikey'])  # BSYNRYMUTXBXSQ-UHFFFAOYSA-N

# Validate RDKit results (sample of 50 compounds)
validation = validate_dataframe_canonicalization(
    df,
    smiles_col='smiles',
    rdkit_canonical_col='smiles_canonical',
    rdkit_inchikey_col='inchikey_calculated',
    sample_size=50
)
match_rate = validation['inchikey_match'].mean() * 100
print(f"InChIKey match rate: {match_rate:.1f}%")  # Expected: >99%

# Rescue failed SMILES
failed_smiles = df[~df['valid_smiles']]['smiles'].tolist()
for smiles in failed_smiles:
    result = standardize_smiles(smiles)
    if result:
        # Update dataframe with rescued values
        ...
```

**When to Use**:
- ✅ Validate ChEMBL data (ensure consistency with source)
- ✅ Rescue failed SMILES (edge cases RDKit can't handle)
- ✅ Quality control (cross-validate a sample)
- ❌ Bulk processing (too slow)
- ❌ Descriptor calculation (not available)
- ❌ Fingerprints (not available)

**Performance Comparison**:

| Method | 1 compound | 100 compounds | 1000 compounds |
|--------|------------|---------------|----------------|
| **RDKit** | <1ms | <100ms | <1s |
| **ChEMBL Utils** | ~200ms | ~20s | ~3min |

**Recommendation**: Use ChEMBL Utils for validation (sample 5-10%), not bulk processing.

---

## Notebooks Guide

### 01_data_exploration.ipynb

**Purpose**: Understand raw ChEMBL and BindingDB datasets.

**Key Analyses**:
- Dataset statistics (rows, columns, dtypes)
- Activity distribution (Ki, IC50, Kd, EC50)
- SMILES validity checks
- Species breakdown
- Missing value analysis

**Outputs**:
- Exploratory plots
- Data quality summary

---

### 02_data_acquisition.ipynb

**Purpose**: Fetch TAAR1 data from ChEMBL and BindingDB APIs.

**ChEMBL Fetching**:
```python
from chembl_webresource_client.new_client import new_client

# Get TAAR1 target
target = new_client.target.search('TAAR1')
target_chembl_id = target[0]['target_chembl_id']

# Fetch activities
activities = new_client.activity.filter(
    target_chembl_id=target_chembl_id,
    type__in=['Ki', 'IC50', 'Kd', 'EC50'],
    organism__in=['Mus musculus', 'Rattus norvegicus']
)
```

**BindingDB Fetching**:
- Manual download from BindingDB website
- Filter for TAAR1 target (UniProt: Q923W8)

**Outputs**:
- `Data/raw/chembl_taar1_mouse.csv`
- `Data/raw/chembl_taar1_rat.csv`
- `Data/raw/bindingdb_taar1_mouse.csv`

**Time estimate**: 10-30 minutes (API-dependent)

---

### 03_data_preprocessing_integrated.ipynb

**Purpose**: Filter, clean, and prepare data for feature engineering.

**10-Phase Pipeline**: See [Data Pipeline](#data-pipeline) section.

**Critical Tasks**:
- **Task 3.2**: Filter measurement types ⚠️ **CRITICAL FIX** - prevents ChEMBL data loss
- **Task 3.3**: Filter exact values (remove inequalities)
- **Task 3.5**: Filter pActivity range (4-11)

**Outputs**:
- `Data/cache/chembl_mouse_filtered.pkl` (~2,381 compounds)
- `Data/cache/chembl_rat_filtered.pkl` (~2,018 compounds)
- `Data/cache/bindingdb_mouse_filtered.pkl` (~4,662 compounds)

**Time estimate**: 5-10 minutes

---

### 03b_feature_engineering.ipynb

**Purpose**: Canonicalize SMILES, compute descriptors, generate fingerprints.

**Key Phases**:
- **PHASE 4**: RDKit canonicalization
- **PHASE 4.5**: ChEMBL Utils validation (optional)
- **PHASE 5**: Dataset combination
- **PHASE 5.5**: UniChem linking (optional)
- **PHASE 6**: Replicate aggregation
- **PHASE 8**: Descriptor computation (200+)
- **PHASE 9**: Fingerprint generation

**Outputs**:
- `Data/processed/mouse_binding_unified.csv` (~5,500 compounds)
- `Data/processed/rat_binding_unified.csv` (~2,800 compounds)
- `Data/processed/mouse_descriptors.pkl` (200+ columns)
- `Data/processed/mouse_fingerprints.pkl` (Morgan, MACCS)

**Time estimate**: 15-30 minutes

---

### 04_baseline_models.ipynb

**Purpose**: Train and evaluate baseline ML models.

**Models**:
1. **Random Forest**: Ensemble decision trees
2. **XGBoost**: Gradient boosted trees
3. **Support Vector Machine**: Kernel-based regression

**Validation**:
- Scaffold-based splitting (avoid data leakage)
- 5-fold cross-validation
- Performance metrics: R², RMSE, MAE

**Outputs**:
- Trained models saved to `Models/`
- Performance plots
- MLflow experiment logs

**Time estimate**: 30-60 minutes

---

### 05_advanced_models.ipynb

**Purpose**: Train deep learning and graph neural network models.

**Models**:
1. **Deep Neural Network**: Multi-layer perceptron
2. **Graph Convolutional Network**: Molecular graph representation
3. **Message Passing Neural Network**: Advanced GNN

**Validation**:
- Same splitting strategy as baseline
- Hyperparameter tuning
- Ensemble voting

**Outputs**:
- Best models saved to `Models/`
- Learning curves
- Ensemble predictions

**Time estimate**: 1-2 hours (GPU recommended)

---

## File Structure

```
TAAR1_QSAR_Project/
│
├── README.md                          # This file
├── ARCHITECTURE.md                    # Technical architecture
├── KNOWLEDGE_BASE.md                  # Domain knowledge and references
├── PROJECT_SUMMARY.md                 # Optimization summary
├── PROGRESS_STATUS.md                 # Current status and milestones
├── CLAUDE.md                          # Claude Code instructions
├── MDC_CLEANUP_SUMMARY.md             # .mdc rules consolidation log
├── setup_environment.py               # Environment validation script
├── .project_state.json                # Project state tracking (auto-generated)
├── .gitignore                         # Git ignore rules
│
├── .cursor/
│   └── rules/                         # Autonomous agent rules (.mdc)
│       ├── autonomous-agent-core.mdc           # Core agent behavior
│       ├── taar1-project-management.mdc        # Task and milestone tracking
│       ├── taar1-cheminformatics.mdc           # Molecular processing rules
│       ├── taar1-machine-learning.mdc          # ML model development
│       ├── taar1-data-engineering.mdc          # Data pipeline rules
│       ├── taar1-logic-engine.mdc              # Prolog integration
│       ├── taar1-testing-validation.mdc        # Testing protocols
│       ├── taar1-deployment-production.mdc     # Production deployment
│       ├── taar1-general-notes.mdc             # General notes and context
│       ├── taar1-project-structure.mdc         # File organization
│       ├── taar1-task-management.mdc           # Task tracking
│       └── taar1-mdc-rules.mdc                 # Meta-rules for .mdc files
│
├── Source/                            # Main source code
│   ├── __init__.py
│   ├── requirements.txt               # Python dependencies
│   ├── unichem_api.py                 # UniChem API wrapper
│   ├── chembl_utils_api.py            # ChEMBL Utils API wrapper
│   └── models/                        # Model implementations
│       └── __init__.py
│
├── Data/                              # Datasets and cache
│   ├── raw/                           # Raw data from APIs
│   │   ├── chembl_taar1_mouse.csv
│   │   ├── chembl_taar1_rat.csv
│   │   └── bindingdb_taar1_mouse.csv
│   ├── cache/                         # Intermediate filtered datasets
│   │   ├── chembl_mouse_filtered.pkl
│   │   ├── chembl_rat_filtered.pkl
│   │   └── bindingdb_mouse_filtered.pkl
│   └── processed/                     # Final processed datasets
│       ├── mouse_binding_unified.csv
│       ├── rat_binding_unified.csv
│       ├── mouse_descriptors.pkl
│       ├── mouse_fingerprints.pkl
│       ├── rat_descriptors.pkl
│       └── rat_fingerprints.pkl
│
├── Notebooks/                         # Jupyter notebooks (execute in order)
│   ├── 01_data_exploration.ipynb      # Phase 1: Data exploration and QA
│   ├── 02_data_acquisition.ipynb      # Phase 1: ChEMBL/BindingDB fetching
│   ├── 03_data_preprocessing_integrated.ipynb  # Phase 1: Filtering (10-phase pipeline)
│   ├── 03b_feature_engineering.ipynb  # Phase 1: Feature engineering
│   ├── 04_baseline_models.ipynb       # Phase 2: RF, XGBoost, SVM
│   ├── 05_advanced_models.ipynb       # Phase 2: Deep learning, GNNs
│   ├── 06_model_optimization.ipynb    # TODO - Phase 2: Hyperparameter tuning
│   ├── 07_logic_engine.ipynb          # TODO - Phase 3: Prolog knowledge base
│   ├── 08_hybrid_system.ipynb         # TODO - Phase 3: ML + Logic integration
│   ├── 09_final_evaluation.ipynb      # TODO - Phase 3: Final validation
│   └── examples/                      # Example notebooks
│
├── Tests/                             # Test suites (pytest framework)
│   ├── test_data_pipeline.py
│   ├── test_descriptors.py
│   └── test_models.py
│
├── Docs/                              # Documentation
│   ├── UNICHEM_INTEGRATION.md         # UniChem API guide
│   ├── CHEMBL_UTILS_INTEGRATION.md    # ChEMBL Utils API guide
│   ├── CHEMINFORMATICS.md             # Cheminformatics concepts
│   ├── DATA-ENGINEERING.md            # Data engineering notes
│   └── MACHINE-LEARNING.md            # ML model documentation
│
├── Models/                            # Trained model artifacts
│   ├── baseline/
│   │   ├── random_forest_model.pkl
│   │   ├── xgboost_model.pkl
│   │   └── svm_model.pkl
│   └── advanced/
│       ├── dnn_model.pt
│       └── gcn_model.pt
│
├── Logs/                              # Logging and error tracking
│   ├── errors.log
│   └── pipeline.log
│
└── Artifacts/                         # Submission artifacts for 3-phase capstone
    ├── artifact_1/                    # Phase 1 deliverable
    ├── artifact_2/                    # Phase 2 deliverable
    └── artifact_3/                    # Phase 3 deliverable
```

---

## Troubleshooting

### ChEMBL Data Loss (0 rows after filtering)

**Problem**: ChEMBL datasets filtered to 0 rows during preprocessing.

**Diagnosis**:
```python
# Check measurement types before filtering
chembl_mouse['measurement_type'].value_counts()
# Output: k_off, kon (kinetic measurements with empty Standard Value)
```

**Solution**:
- Run updated `03_data_preprocessing_integrated.ipynb` with Task 3.2 fix
- Measurement type filter now applied BEFORE relation filter

**Expected Recovery**: ~4,400 compounds

---

### RDKit Installation Issues

**Problem**: `ModuleNotFoundError: No module named 'rdkit'`

**Solution**:
```bash
# Use Conda (recommended)
conda install -c conda-forge rdkit

# Or build from source (advanced)
# Follow: https://www.rdkit.org/docs/Install.html
```

---

### UniChem API Timeout

**Problem**: `Connection timeout` when querying UniChem.

**Solution**:
- Increase timeout: `get_sources_by_inchikey(inchikey, retry_count=5)`
- Check internet connection
- Try again later (API might be slow)

---

### ChEMBL Utils Validation Low Match Rate

**Problem**: InChIKey match rate <99%.

**Diagnosis**:
- Check RDKit version (update to latest)
- Examine mismatches: `validation[~validation['inchikey_match']]`
- Check for stereochemistry issues

**Expected**: >99% InChIKey match, >95% SMILES match

---

### Memory Error During Descriptor Computation

**Problem**: `MemoryError` when computing Mordred descriptors.

**Solution**:
```python
# Process in batches
batch_size = 1000
for i in range(0, len(df), batch_size):
    batch = df.iloc[i:i+batch_size]
    descriptors = compute_descriptors(batch)
    save_batch(descriptors, i)
```

---

### Jupyter Kernel Crashes

**Problem**: Kernel dies during long-running cells.

**Solution**:
- Increase kernel timeout in Jupyter config
- Process data in smaller chunks
- Clear output cells before re-running
- Monitor memory usage: `htop` or Activity Monitor

---

## Development Roadmap

### ✅ Phase 1: Data Acquisition & Engineering (Weeks 1-4) - COMPLETE

**Completed**:
- [x] ChEMBL and BindingDB data fetching
- [x] 10-phase preprocessing pipeline
- [x] SMILES canonicalization (RDKit)
- [x] Descriptor computation (200+ features)
- [x] Fingerprint generation (Morgan, MACCS)
- [x] UniChem API integration
- [x] ChEMBL Utils API integration
- [x] Bug fix: ChEMBL data filtering

**Deliverable**: Artifact 1 ✅

---

### ✅ Phase 2: Machine Learning Pipeline (Weeks 5-8) - COMPLETE

**Completed**:
- [x] Baseline models (Random Forest, XGBoost, SVM)
- [x] Advanced models (Deep Learning, GNN)
- [x] Scaffold-based splitting
- [x] 5-fold cross-validation
- [x] MLflow experiment tracking

**In Progress**:
- [ ] Hyperparameter tuning (notebook 06)
- [ ] Ensemble optimization
- [ ] External validation set evaluation

**Deliverable**: Artifact 2 (in progress)

---

### 🔲 Phase 3: Logic Integration & Deployment (Weeks 9-12) - TODO

**Planned**:
- [ ] Prolog knowledge base development (notebook 07)
- [ ] TAAR1-specific pharmacophore rules
- [ ] Hybrid AI system integration (notebook 08)
- [ ] Final evaluation and validation (notebook 09)
- [ ] Web interface deployment
- [ ] Documentation and submission

**Deliverable**: Artifact 3 (planned)

---

## References

### APIs and Databases

- **ChEMBL**: https://www.ebi.ac.uk/chembl/
- **BindingDB**: https://www.bindingdb.org/
- **UniChem**: https://www.ebi.ac.uk/unichem/
- **ChEMBL Utils API**: https://chembl.gitbook.io/chembl-interface-documentation/web-services/cheminformatic-utils-web-services
- **PubChem**: https://pubchem.ncbi.nlm.nih.gov/

### Software and Libraries

- **RDKit**: https://www.rdkit.org/docs/
- **Mordred**: https://github.com/mordred-descriptor/mordred
- **scikit-learn**: https://scikit-learn.org/
- **XGBoost**: https://xgboost.readthedocs.io/
- **PyTorch**: https://pytorch.org/
- **PyTorch Geometric**: https://pytorch-geometric.readthedocs.io/
- **MLflow**: https://mlflow.org/

### Domain Knowledge

- **TAAR1 Review**: Lindemann, L., & Hoener, M. C. (2005). *Trends in Pharmacological Sciences*
- **QSAR Validation**: Tropsha, A. (2010). *Molecular Informatics*
- **InChI/InChIKey**: https://www.inchi-trust.org/

---

## License

Academic use only - Flinders University COMP3742 Capstone Project

**Student**: Hassan (Alia0024)
**Supervisor**: Dr. Pramod Nair
**Institution**: Flinders University
**Course**: COMP3742 Artificial Intelligence
**Year**: 2025

---

## Acknowledgments

- **Dr. Pramod Nair**: Project supervision and guidance
- **ChEMBL Team**: Open bioactivity database
- **BindingDB**: Binding affinity data
- **RDKit Community**: Cheminformatics toolkit
- **Flinders University**: Academic support

---

**Last Updated**: 2025-10-05
**Version**: 2.0.0
**Status**: Phase 2 in progress
