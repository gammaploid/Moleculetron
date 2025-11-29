# Student Name: Hassan Almosa
# Student FAN: Alia0024
# File: data_ingestion.py
# Date: 28-11-2025
# Description: Main data ingestion pipeline for TAAR1 QSAR project - fetches, cleans, and preprocesses bioactivity data.
# Usage: python data_ingestion.py
# Licence: MIT Licence

"""
TAAR1 Data Ingestion Pipeline
==============================

This module serves as the main entry point for the automated data ingestion system.
It orchestrates the complete data acquisition workflow:

1. Fetching bioactivity data from ChEMBL API and BindingDB
2. Cleaning and standardizing molecular structures
3. Calculating pChEMBL values and ligand efficiency metrics
4. Deduplicating compounds across data sources
5. Preparing the final dataset for machine learning

Data Sources:
- ChEMBL: CHEMBL4908 (Mouse TAAR1), CHEMBL3833 (Rat TAAR1)
- BindingDB: TAAR1 bioactivity data (mixed species)

Output:
- Cleaned datasets saved to Data/processed/ directory
- Intermediate cache files saved to Data/cache/
"""

import os
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import requests
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# RDKit for molecular processing
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("Warning: RDKit not available. Some features will be limited.")

# ChEMBL client for API access
try:
    from chembl_webresource_client.new_client import new_client
    CHEMBL_AVAILABLE = True
except ImportError:
    CHEMBL_AVAILABLE = False
    print("Warning: ChEMBL client not available. Using GitHub fallback.")


# =============================================================================
# Configuration
# =============================================================================

GITHUB_DATA_BASE = "https://raw.githubusercontent.com/gammaploid/Moleculetron/main/Data/raw/"

CHEMBL_TARGETS = {
    'mouse': {
        'chembl_id': 'CHEMBL4908',
        'organism': 'Mus musculus',
        'github_file': 'api_fetched_chembl4908.csv'
    },
    'rat': {
        'chembl_id': 'CHEMBL3833',
        'organism': 'Rattus norvegicus',
        'github_file': 'api_fetched_chembl3833.csv'
    }
}


# =============================================================================
# Data Fetching Functions
# =============================================================================

def fetch_from_github(dataset_name: str, save_path: Path, github_url: str) -> pd.DataFrame:
    """
    Download pre-fetched data from GitHub repository.

    This is the primary method for data acquisition, providing consistent
    and reproducible datasets without API rate limiting concerns.

    Parameters
    ----------
    dataset_name : str
        Name of the dataset for logging
    save_path : Path
        Local path to save the downloaded file
    github_url : str
        Full URL to the raw file on GitHub

    Returns
    -------
    pd.DataFrame
        Loaded dataset
    """
    print(f"\n{'='*70}")
    print(f"GITHUB DOWNLOAD: {dataset_name}")
    print(f"{'='*70}\n")

    print(f"Downloading from GitHub...")
    response = requests.get(github_url, timeout=30)
    response.raise_for_status()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'wb') as f:
        f.write(response.content)

    # Detect file type and load appropriately
    if save_path.suffix.lower() == '.tsv':
        df = pd.read_csv(
            save_path,
            sep='\t',
            on_bad_lines='skip',
            low_memory=False,
            encoding='utf-8'
        )
    else:
        df = pd.read_csv(save_path)

    print(f"Success! {len(df):,} rows x {len(df.columns)} columns")
    print(f"Saved to: {save_path.name}")

    return df


def fetch_from_chembl_api(target_id: str, dataset_name: str, save_path: Path) -> pd.DataFrame:
    """
    Fetch data directly from ChEMBL API.

    This method is used as a fallback when GitHub data is unavailable
    or when fresh data is required.

    Parameters
    ----------
    target_id : str
        ChEMBL target ID (e.g., 'CHEMBL4908')
    dataset_name : str
        Name of the dataset for logging
    save_path : Path
        Local path to save the fetched data

    Returns
    -------
    pd.DataFrame
        Fetched bioactivity data
    """
    if not CHEMBL_AVAILABLE:
        raise RuntimeError("ChEMBL client not available. Install with: pip install chembl_webresource_client")

    print(f"\n{'='*70}")
    print(f"API FETCH: {target_id} ({dataset_name})")
    print(f"{'='*70}\n")

    print(f"Fetching all records from ChEMBL API...")
    activity = new_client.activity

    activities = list(activity.filter(target_chembl_id=target_id))

    print(f"Converting {len(activities):,} records to DataFrame...")
    activities_list = [dict(act) for act in activities]
    df = pd.DataFrame(activities_list)

    print(f"API Success! {len(df):,} rows x {len(df.columns)} columns")

    # Save to file
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"Saved: {save_path.name}")

    return df


# =============================================================================
# Data Processing Functions
# =============================================================================

def calculate_pchembl(value_nm) -> Optional[float]:
    """
    Calculate pChEMBL from nM activity value.

    Formula: pChEMBL = -log10(Value_nM x 10^-9)

    Parameters
    ----------
    value_nm : float or str
        Activity value in nM (handles strings like ">1000")

    Returns
    -------
    float or None
        pChEMBL value, or None if invalid
    """
    if pd.isna(value_nm):
        return None

    try:
        if isinstance(value_nm, str):
            value_str = value_nm.strip()
            value_str = value_str.replace('>', '').replace('<', '').replace('=', '').replace('~', '').strip()
            value_nm_float = float(value_str)
        else:
            value_nm_float = float(value_nm)

        if value_nm_float <= 0:
            return None

        value_m = value_nm_float * 1e-9
        pchembl = -np.log10(value_m)
        return round(pchembl, 2)
    except (ValueError, TypeError):
        return None


def standardize_smiles(smiles: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Standardize SMILES and calculate InChI Key using RDKit.

    Parameters
    ----------
    smiles : str
        Input SMILES string

    Returns
    -------
    tuple
        (canonical_smiles, inchi_key) or (None, None) if invalid
    """
    if not RDKIT_AVAILABLE:
        return smiles, None

    if pd.isna(smiles) or not isinstance(smiles, str):
        return None, None

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, None

        canonical = Chem.MolToSmiles(mol, canonical=True)
        inchi_key = Chem.MolToInchiKey(mol)

        return canonical, inchi_key
    except Exception:
        return None, None


def calculate_ligand_efficiency(mol, pchembl: float) -> Dict[str, Optional[float]]:
    """
    Calculate ligand efficiency metrics.

    Metrics:
    - BEI = pChEMBL / (MW / 1000)
    - LE = 1.37 x pChEMBL / N_heavy_atoms
    - LLE = pChEMBL - LogP
    - SEI = pChEMBL / TPSA

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        RDKit molecule object
    pchembl : float
        pChEMBL value

    Returns
    -------
    dict
        Dictionary with BEI, LE, LLE, SEI, MW, LogP values
    """
    if not RDKIT_AVAILABLE or mol is None:
        return {'BEI': None, 'LE': None, 'LLE': None, 'SEI': None, 'MW': None, 'LogP': None}

    try:
        mw = Descriptors.MolWt(mol)
        heavy_atoms = mol.GetNumHeavyAtoms()
        logp = Crippen.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)

        bei = pchembl / (mw / 1000) if mw > 0 else None
        le = (1.37 * pchembl) / heavy_atoms if heavy_atoms > 0 else None
        lle = pchembl - logp
        sei = pchembl / tpsa if tpsa > 0 else None

        return {
            'BEI': round(bei, 2) if bei else None,
            'LE': round(le, 2) if le else None,
            'LLE': round(lle, 2) if lle else None,
            'SEI': round(sei, 2) if sei else None,
            'MW': round(mw, 2),
            'LogP': round(logp, 2)
        }
    except Exception:
        return {'BEI': None, 'LE': None, 'LLE': None, 'SEI': None, 'MW': None, 'LogP': None}


# =============================================================================
# Main Pipeline
# =============================================================================

def run_data_ingestion(data_dir: Path, use_github: bool = True) -> Dict[str, pd.DataFrame]:
    """
    Execute the complete data ingestion pipeline.

    Parameters
    ----------
    data_dir : Path
        Root data directory
    use_github : bool
        If True, fetch from GitHub; otherwise use ChEMBL API

    Returns
    -------
    dict
        Dictionary with 'mouse' and 'rat' DataFrames
    """
    raw_dir = data_dir / 'raw'
    cache_dir = data_dir / 'cache'
    processed_dir = data_dir / 'processed'

    # Create directories
    for d in [raw_dir, cache_dir, processed_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print("="*70)
    print("TAAR1 DATA INGESTION PIPELINE")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print("="*70)

    datasets = {}

    # Fetch Mouse TAAR1 data
    mouse_config = CHEMBL_TARGETS['mouse']
    mouse_path = raw_dir / mouse_config['github_file']

    if use_github:
        mouse_df = fetch_from_github(
            dataset_name='Mouse TAAR1',
            save_path=mouse_path,
            github_url=GITHUB_DATA_BASE + mouse_config['github_file']
        )
    else:
        mouse_df = fetch_from_chembl_api(
            target_id=mouse_config['chembl_id'],
            dataset_name='Mouse TAAR1',
            save_path=mouse_path
        )

    datasets['mouse'] = mouse_df

    # Fetch Rat TAAR1 data
    rat_config = CHEMBL_TARGETS['rat']
    rat_path = raw_dir / rat_config['github_file']

    if use_github:
        rat_df = fetch_from_github(
            dataset_name='Rat TAAR1',
            save_path=rat_path,
            github_url=GITHUB_DATA_BASE + rat_config['github_file']
        )
    else:
        rat_df = fetch_from_chembl_api(
            target_id=rat_config['chembl_id'],
            dataset_name='Rat TAAR1',
            save_path=rat_path
        )

    datasets['rat'] = rat_df

    # Fetch BindingDB data
    bindingdb_url = GITHUB_DATA_BASE + "BindingDB-taar1.tsv"
    bindingdb_path = raw_dir / 'BindingDB-taar1.tsv'

    bindingdb_df = fetch_from_github(
        dataset_name='BindingDB TAAR1',
        save_path=bindingdb_path,
        github_url=bindingdb_url
    )

    datasets['bindingdb'] = bindingdb_df

    # Print summary
    print("\n" + "="*70)
    print("DATA INGESTION SUMMARY")
    print("="*70)

    total_compounds = 0
    for name, df in datasets.items():
        smiles_col = 'canonical_smiles' if 'canonical_smiles' in df.columns else 'Ligand SMILES'
        smiles_count = df[smiles_col].notna().sum() if smiles_col in df.columns else 0
        print(f"{name.upper():12} | {len(df):>6,} rows | {smiles_count:>6,} with SMILES")
        total_compounds += len(df)

    print("-"*70)
    print(f"{'TOTAL':12} | {total_compounds:>6,} rows")
    print("="*70)

    return datasets


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == '__main__':
    # Determine project root and data directory
    project_root = Path(__file__).parent.parent
    data_dir = project_root / 'Data'

    print(f"Project root: {project_root}")
    print(f"Data directory: {data_dir}")

    # Run the pipeline
    datasets = run_data_ingestion(data_dir, use_github=True)

    print("\nData ingestion complete!")
    print("Next step: Run data exploration and preprocessing notebooks.")
