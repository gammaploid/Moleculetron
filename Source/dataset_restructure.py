# Student Name: Hassan Almosa
# Student FAN: Alia0024
# File: dataset_restructure.py
# Date: 28-11-2025
# Description: TAAR1 Dataset Restructuring Pipeline - filters, processes, and deduplicates bioactivity data.
# Usage: python dataset_restructure.py (or import TAAR1DatasetRestructure class)
# Licence: MIT Licence

"""
TAAR1 Dataset Restructuring Pipeline
=====================================

Implements the complete data restructuring plan for TAAR1 QSAR project.

Phases:
    Phase 2: ChEMBL dataset processing
    Phase 3: BindingDB dataset processing
    Phase 4: Deduplication
    Phase 5: Feature engineering (3D conformers with parallelization)
    Phase 6: Final dataset assembly
"""

import os
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional

# RDKit
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem, Crippen, rdMolDescriptors, Descriptors3D
from rdkit import DataStructs

# Parallelization
from joblib import Parallel, delayed
import multiprocessing


class TAAR1DatasetRestructure:
    """Main class for dataset restructuring pipeline."""

    def __init__(self, data_dir: Path):
        """
        Initialize restructure pipeline.

        Parameters
        ----------
        data_dir : Path
            Root data directory containing raw/, cache/, processed/ subdirectories
        """
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / 'raw'
        self.cache_dir = self.data_dir / 'cache'
        self.processed_dir = self.data_dir / 'processed'

        # Create directories if they don't exist
        self.cache_dir.mkdir(exist_ok=True)
        self.processed_dir.mkdir(exist_ok=True)

        # Storage for datasets
        self.chembl_mouse_raw = None
        self.chembl_rat_raw = None
        self.bindingdb_raw = None

        self.chembl_mouse_filtered = None
        self.chembl_rat_filtered = None
        self.bindingdb_filtered = None

        self.mouse_final = None
        self.rat_final = None

    # ============================================================================
    # PHASE 2: ChEMBL Dataset Processing
    # ============================================================================

    def load_chembl_datasets(self) -> None:
        """Load ChEMBL datasets with automatic delimiter detection."""
        print("\n" + "="*70)
        print("PHASE 2: ChEMBL Dataset Processing")
        print("="*70)

        # Detect delimiter
        chembl_mouse_path = self.raw_dir / 'Taar1-Assays-Bioactives-CHEMBL4908.csv'
        chembl_rat_path = self.raw_dir / 'Taar1-Assays-Bioactives-CHEMBL3833.csv'

        def detect_delimiter(file_path):
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                first_line = f.readline()
                return ';' if first_line.count(';') > first_line.count(',') else ','

        delim_mouse = detect_delimiter(chembl_mouse_path)
        delim_rat = detect_delimiter(chembl_rat_path)

        print(f"Loading ChEMBL datasets...")
        print(f"  Mouse delimiter: '{delim_mouse}'")
        print(f"  Rat delimiter: '{delim_rat}'")

        self.chembl_mouse_raw = pd.read_csv(
            chembl_mouse_path,
            sep=delim_mouse,
            low_memory=False,
            encoding='utf-8',
            on_bad_lines='skip'
        )

        self.chembl_rat_raw = pd.read_csv(
            chembl_rat_path,
            sep=delim_rat,
            low_memory=False,
            encoding='utf-8',
            on_bad_lines='skip'
        )

        print(f"Loaded CHEMBL4908 (Mouse): {len(self.chembl_mouse_raw):,} rows")
        print(f"Loaded CHEMBL3833 (Rat): {len(self.chembl_rat_raw):,} rows")

    def filter_chembl_dataset(
        self,
        df: pd.DataFrame,
        species: str
    ) -> pd.DataFrame:
        """
        Filter ChEMBL dataset according to restructuring plan.

        Filtering Rules:
        ----------------
        1. Assay Type = "B" (Binding assays only)
        2. Standard Type in ["Ki", "IC50"] only
        3. Keep only rows with pChEMBL values

        Parameters
        ----------
        df : pd.DataFrame
            Raw ChEMBL dataset
        species : str
            'Mouse' or 'Rat' for logging

        Returns
        -------
        pd.DataFrame
            Filtered dataset
        """
        print(f"\n--- Filtering ChEMBL {species} Dataset ---")
        initial_count = len(df)

        # Step 1: Filter Assay Type = "B"
        df_filtered = df[df['Assay Type'] == 'B'].copy()
        print(f"After Assay Type='B' filter: {len(df_filtered):,} rows "
              f"(removed {initial_count - len(df_filtered):,})")

        # Step 2: Filter Standard Type in ["Ki", "IC50"]
        df_filtered = df_filtered[df_filtered['Standard Type'].isin(['Ki', 'IC50'])].copy()
        print(f"After Standard Type=['Ki','IC50'] filter: {len(df_filtered):,} rows "
              f"(removed {len(df) - len(df_filtered):,})")

        # Step 3: Remove rows with missing pChEMBL
        before_pchembl = len(df_filtered)
        df_filtered = df_filtered[df_filtered['pChEMBL Value'].notna()].copy()
        print(f"After pChEMBL filter: {len(df_filtered):,} rows "
              f"(removed {before_pchembl - len(df_filtered):,} missing pChEMBL)")

        # Summary
        retention_rate = (len(df_filtered) / initial_count) * 100
        print(f"\nSummary: {initial_count:,} -> {len(df_filtered):,} rows "
              f"({retention_rate:.1f}% retained)")

        return df_filtered

    def calculate_pchembl(self, value_nm) -> Optional[float]:
        """
        Calculate pChEMBL from nM value.

        Formula: pChEMBL = -log10(Value_nM x 10^-9)

        Parameters
        ----------
        value_nm : float or str
            Activity value in nM (Ki, IC50, or Kd)
            Can handle strings like ">1000" or "<10" by extracting numeric value

        Returns
        -------
        float or None
            pChEMBL value, or None if input is invalid
        """
        if pd.isna(value_nm):
            return None

        try:
            # Handle string values
            if isinstance(value_nm, str):
                # Remove comparison operators (>, <, >=, <=, ~)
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

    def calculate_ligand_efficiency_metrics(
        self,
        mol: Chem.Mol,
        pchembl: float
    ) -> Dict[str, Optional[float]]:
        """
        Calculate all ligand efficiency metrics.

        Metrics:
        --------
        - BEI = pChEMBL / (MW / 1000)
        - LE = 1.37 x pChEMBL / N_heavy_atoms
        - LLE = pChEMBL - LogP
        - SEI = pChEMBL / TPSA

        Parameters
        ----------
        mol : Chem.Mol
            RDKit molecule object
        pchembl : float
            pChEMBL value

        Returns
        -------
        dict
            Dictionary with BEI, LE, LLE, SEI values
        """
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
        except Exception as e:
            print(f"Error calculating metrics: {e}")
            return {
                'BEI': None,
                'LE': None,
                'LLE': None,
                'SEI': None,
                'MW': None,
                'LogP': None
            }

    def get_summary(self) -> None:
        """Print summary of current pipeline state."""
        print("\n" + "="*70)
        print("PIPELINE STATUS SUMMARY")
        print("="*70)

        if self.chembl_mouse_filtered is not None:
            print(f"ChEMBL Mouse (filtered): {len(self.chembl_mouse_filtered):,} rows")
        else:
            print(f"ChEMBL Mouse: Not processed")

        if self.chembl_rat_filtered is not None:
            print(f"ChEMBL Rat (filtered): {len(self.chembl_rat_filtered):,} rows")
        else:
            print(f"ChEMBL Rat: Not processed")

        if self.bindingdb_filtered is not None:
            print(f"BindingDB (filtered): {len(self.bindingdb_filtered):,} rows")
            if 'Species' in self.bindingdb_filtered.columns:
                species_counts = self.bindingdb_filtered['Species'].value_counts()
                for species, count in species_counts.items():
                    print(f"  - {species}: {count:,} rows")
        else:
            print(f"BindingDB: Not processed")

        print("="*70)


# ============================================================================
# Main Execution
# ============================================================================

if __name__ == '__main__':
    # Initialize pipeline
    project_root = Path(__file__).parent.parent
    data_dir = project_root / 'Data'

    pipeline = TAAR1DatasetRestructure(data_dir)

    print("TAAR1 Dataset Restructuring Pipeline")
    print("Run the Jupyter notebooks for full execution.")
    print("This script provides the TAAR1DatasetRestructure class for import.")
