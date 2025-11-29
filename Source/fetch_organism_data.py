# Student Name: Hassan Almosa
# Student FAN: Alia0024
# File: fetch_organism_data.py
# Date: 28-11-2025
# Description: TAAR1 Organism-Specific Data Fetching via ChEMBL API for Mouse, Rat, and Human targets.
# Usage: python fetch_organism_data.py
# Licence: MIT Licence

"""
TAAR1 Organism-Specific Data Fetching via ChEMBL API

Fetches TAAR1 bioactivity data for specific organisms:
- Rattus norvegicus (CHEMBL5857)
- Mus musculus (CHEMBL4908)
- Homo sapiens (CHEMBL1075319)
"""

import sys
import time
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import pandas as pd

try:
    from chembl_webresource_client.new_client import new_client
except ImportError:
    print("ChEMBL client not available")
    print("Install with: pip install chembl_webresource_client")
    sys.exit(1)


# Organism-specific TAAR1 targets
ORGANISM_TARGETS = {
    'Rattus norvegicus': {
        'chembl_id': 'CHEMBL5857',
        'common_name': 'Rat',
        'tax_id': 10116
    },
    'Mus musculus': {
        'chembl_id': 'CHEMBL4908',
        'common_name': 'Mouse',
        'tax_id': 10090
    },
    'Homo sapiens': {
        'chembl_id': 'CHEMBL1075319',
        'common_name': 'Human',
        'tax_id': 9606
    }
}


def fetch_target_bioactivities(
    target_chembl_id: str,
    organism: str,
    output_dir: Path,
    use_cache: bool = True
) -> pd.DataFrame:
    """
    Fetch bioactivity data for a specific TAAR1 target organism.

    Parameters
    ----------
    target_chembl_id : str
        ChEMBL target ID (e.g., 'CHEMBL5857' for rat TAAR1)
    organism : str
        Organism name (e.g., 'Rattus norvegicus')
    output_dir : Path
        Directory to save fetched data
    use_cache : bool
        Whether to use cached data if available

    Returns
    -------
    pd.DataFrame
        Bioactivity data for the target
    """
    cache_file = output_dir / f"taar1_{target_chembl_id}_{organism.replace(' ', '_')}.pkl"

    # Check cache
    if use_cache and cache_file.exists():
        print(f"Loading cached data: {cache_file}")
        return pd.read_pickle(cache_file)

    print(f"\nFetching TAAR1 data for {organism} ({target_chembl_id})...")

    try:
        # Initialize ChEMBL clients
        target_client = new_client.target
        activity_client = new_client.activity

        # Verify target exists
        target_info = target_client.get(target_chembl_id)
        if not target_info:
            print(f"Target {target_chembl_id} not found")
            return pd.DataFrame()

        print(f"Target verified: {target_info.get('pref_name', 'Unknown')}")
        print(f"   Organism: {target_info.get('organism', 'Unknown')}")
        print(f"   Target type: {target_info.get('target_type', 'Unknown')}")

        # Fetch activities
        print(f"Fetching bioactivities...")
        activities = activity_client.filter(
            target_chembl_id=target_chembl_id
        ).only([
            'molecule_chembl_id',
            'canonical_smiles',
            'standard_type',
            'standard_relation',
            'standard_value',
            'standard_units',
            'pchembl_value',
            'activity_comment',
            'assay_chembl_id',
            'assay_description',
            'assay_type',
            'bao_format',
            'target_chembl_id',
            'target_organism',
            'document_chembl_id',
            'src_id',
            'type'
        ])

        # Convert to list (triggers API call)
        activities_list = list(activities)
        print(f"Retrieved {len(activities_list)} activity records")

        if not activities_list:
            print(f"No activities found for {target_chembl_id}")
            return pd.DataFrame()

        # Convert to DataFrame
        df = pd.DataFrame(activities_list)

        # Add metadata
        df['data_source'] = 'ChEMBL'
        df['organism'] = organism
        df['fetch_timestamp'] = datetime.now().isoformat()

        # Save to cache
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(cache_file)
        print(f"Saved to cache: {cache_file}")

        return df

    except Exception as e:
        print(f"Error fetching data: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()


def summarize_bioactivity_data(df: pd.DataFrame, organism: str) -> Dict:
    """
    Generate summary statistics for bioactivity data.

    Parameters
    ----------
    df : pd.DataFrame
        Bioactivity data
    organism : str
        Organism name

    Returns
    -------
    Dict
        Summary statistics
    """
    if df.empty:
        return {'organism': organism, 'status': 'no_data'}

    summary = {
        'organism': organism,
        'total_records': len(df),
        'unique_compounds': df['molecule_chembl_id'].nunique() if 'molecule_chembl_id' in df.columns else 0,
        'activity_types': df['standard_type'].value_counts().to_dict() if 'standard_type' in df.columns else {},
        'assay_types': df['assay_type'].value_counts().to_dict() if 'assay_type' in df.columns else {},
        'has_smiles': df['canonical_smiles'].notna().sum() if 'canonical_smiles' in df.columns else 0,
        'has_pchembl': df['pchembl_value'].notna().sum() if 'pchembl_value' in df.columns else 0,
        'fetch_timestamp': datetime.now().isoformat()
    }

    return summary


def main():
    """Main execution function."""
    # Setup directories
    project_root = Path(__file__).parent.parent
    data_dir = project_root / 'Data'
    cache_dir = data_dir / 'cache' / 'organism_specific'
    output_dir = data_dir / 'raw' / 'organism_specific'

    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*70)
    print("TAAR1 ORGANISM-SPECIFIC DATA ACQUISITION")
    print("="*70)

    # Fetch data for each organism
    all_data = []
    summaries = []

    for organism, info in ORGANISM_TARGETS.items():
        target_id = info['chembl_id']

        print(f"\n{'='*70}")
        print(f"Organism: {organism} ({info['common_name']})")
        print(f"Target ID: {target_id}")
        print(f"{'='*70}")

        # Fetch bioactivities
        bioactivity_df = fetch_target_bioactivities(
            target_chembl_id=target_id,
            organism=organism,
            output_dir=cache_dir,
            use_cache=True
        )

        if not bioactivity_df.empty:
            all_data.append(bioactivity_df)

            # Save organism-specific file
            output_file = output_dir / f"taar1_bioactivity_{organism.replace(' ', '_')}_{target_id}.csv"
            bioactivity_df.to_csv(output_file, index=False)
            print(f"Saved CSV: {output_file}")

        # Generate summary
        summary = summarize_bioactivity_data(bioactivity_df, organism)
        summaries.append(summary)

        # Rate limiting
        time.sleep(1)

    # Print summary table
    print("\n" + "="*70)
    print("ACQUISITION SUMMARY")
    print("="*70)
    print(f"{'Organism':<20} {'Target ID':<15} {'Records':<10} {'Compounds':<10}")
    print("-"*70)

    for summary in summaries:
        if summary.get('status') != 'no_data':
            print(f"{summary['organism']:<20} "
                  f"{ORGANISM_TARGETS[summary['organism']]['chembl_id']:<15} "
                  f"{summary['total_records']:<10} "
                  f"{summary['unique_compounds']:<10}")

    print("="*70)
    print("\nData acquisition complete!")


if __name__ == "__main__":
    main()
