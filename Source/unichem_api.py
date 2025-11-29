# Student Name: Hassan Almosa
# Student FAN: Alia0024
# File: unichem_api.py
# Date: 28-11-2025
# Description: UniChem API Integration for cross-referencing compounds between ChEMBL, BindingDB, and PubChem.
# Usage: Import and call functions like get_cross_references(), enrich_dataframe_with_xrefs()
# Licence: MIT Licence

"""
UniChem API Integration for TAAR1 QSAR Project

UniChem is a database that links chemical structures across different sources
using Standard InChIKey as the unique identifier.

This module provides functions to:
1. Query compounds by InChIKey
2. Get cross-references between ChEMBL, BindingDB, PubChem, etc.
3. Link datasets using unified compound identifiers

API Documentation: https://www.ebi.ac.uk/unichem/api/docs
"""

import requests
import pandas as pd
import time
from typing import Dict, List, Optional, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# UniChem API base URL
UNICHEM_API_BASE = "https://www.ebi.ac.uk/unichem/rest"

# Source database IDs (from UniChem documentation)
SOURCE_IDS = {
    'chembl': 1,
    'drugbank': 2,
    'pdb': 3,
    'iuphar': 4,
    'pubchem_dotf': 5,
    'pubchem': 22,  # PubChem Compound
    'kegg_ligand': 6,
    'chebi': 7,
    'zinc': 9,
    'bindingdb': 31,
    'comptox': 32,
    'drugcentral': 34,
}


def get_sources_by_inchikey(inchikey: str, retry_count: int = 3, delay: float = 1.0) -> Optional[List[Dict]]:
    """
    Get all database sources that contain a compound with the given InChIKey.

    Args:
        inchikey: Standard InChIKey (14-char hash)
        retry_count: Number of retries on failure
        delay: Delay between retries (seconds)

    Returns:
        List of source records with src_id and src_compound_id
        Example: [{'src_id': '1', 'src_compound_id': 'CHEMBL123'}, ...]
        Returns None on error

    Example:
        >>> sources = get_sources_by_inchikey('BSYNRYMUTXBXSQ-UHFFFAOYSA-N')
        >>> print(sources)
        [{'src_id': '1', 'src_compound_id': 'CHEMBL1234'},
         {'src_id': '22', 'src_compound_id': '12345678'}]
    """
    url = f"{UNICHEM_API_BASE}/inchikey/{inchikey}"

    for attempt in range(retry_count):
        try:
            response = requests.get(url, timeout=10)

            if response.status_code == 200:
                data = response.json()
                return data if data else []
            elif response.status_code == 404:
                logger.debug(f"InChIKey not found: {inchikey}")
                return []
            else:
                logger.warning(f"API returned status {response.status_code} for {inchikey}")

        except requests.exceptions.RequestException as e:
            logger.warning(f"Request failed (attempt {attempt+1}/{retry_count}): {e}")
            if attempt < retry_count - 1:
                time.sleep(delay)

    return None


def get_cross_references(inchikey: str, source_databases: Optional[List[str]] = None) -> Dict[str, str]:
    """
    Get cross-references for a compound across multiple databases.

    Args:
        inchikey: Standard InChIKey
        source_databases: List of database names to include (e.g., ['chembl', 'pubchem', 'bindingdb'])
                         If None, returns all available sources

    Returns:
        Dictionary mapping source_name -> compound_id
        Example: {'chembl': 'CHEMBL1234', 'pubchem': '12345678', 'bindingdb': '50012345'}

    Example:
        >>> xrefs = get_cross_references('BSYNRYMUTXBXSQ-UHFFFAOYSA-N', ['chembl', 'pubchem'])
        >>> print(xrefs)
        {'chembl': 'CHEMBL1234', 'pubchem': '12345678'}
    """
    sources = get_sources_by_inchikey(inchikey)

    if sources is None:
        logger.error(f"Failed to get sources for InChIKey: {inchikey}")
        return {}

    if not sources:
        return {}

    # Create reverse mapping from source_id to name
    id_to_name = {str(v): k for k, v in SOURCE_IDS.items()}

    # Build cross-reference dictionary
    xrefs = {}
    for source in sources:
        src_id = str(source.get('src_id', ''))
        src_compound_id = source.get('src_compound_id', '')

        # Get source name
        src_name = id_to_name.get(src_id, f'source_{src_id}')

        # Filter by requested databases if specified
        if source_databases and src_name not in source_databases:
            continue

        xrefs[src_name] = src_compound_id

    return xrefs


def enrich_dataframe_with_xrefs(df: pd.DataFrame,
                                 inchikey_col: str = 'inchikey',
                                 target_databases: Optional[List[str]] = None,
                                 batch_size: int = 100) -> pd.DataFrame:
    """
    Enrich a dataframe with cross-reference IDs from UniChem.

    Adds columns for each target database (e.g., 'chembl_id', 'pubchem_id', 'bindingdb_id')

    Args:
        df: DataFrame with InChIKey column
        inchikey_col: Name of InChIKey column
        target_databases: List of databases to get IDs for (default: ['chembl', 'pubchem', 'bindingdb'])
        batch_size: Number of compounds to process before logging progress

    Returns:
        DataFrame with additional cross-reference columns

    Example:
        >>> df_enriched = enrich_dataframe_with_xrefs(df, target_databases=['chembl', 'pubchem'])
        >>> print(df_enriched.columns)
        ['inchikey', 'smiles', 'chembl_id', 'pubchem_id', ...]
    """
    if target_databases is None:
        target_databases = ['chembl', 'pubchem', 'bindingdb']

    logger.info(f"Enriching {len(df)} compounds with {target_databases} IDs...")

    # Initialize new columns
    for db in target_databases:
        df[f'{db}_id'] = None

    # Get unique InChIKeys
    unique_inchikeys = df[inchikey_col].dropna().unique()
    logger.info(f"Processing {len(unique_inchikeys)} unique InChIKeys...")

    # Create mapping from InChIKey to cross-references
    inchikey_to_xrefs = {}

    for i, inchikey in enumerate(unique_inchikeys):
        xrefs = get_cross_references(inchikey, target_databases)
        inchikey_to_xrefs[inchikey] = xrefs

        # Progress logging
        if (i + 1) % batch_size == 0:
            logger.info(f"Processed {i + 1}/{len(unique_inchikeys)} InChIKeys...")
            time.sleep(0.5)  # Rate limiting

    # Apply cross-references to dataframe
    for db in target_databases:
        df[f'{db}_id'] = df[inchikey_col].map(
            lambda key: inchikey_to_xrefs.get(key, {}).get(db, None)
        )

    # Report statistics
    for db in target_databases:
        n_mapped = df[f'{db}_id'].notna().sum()
        pct = 100 * n_mapped / len(df)
        logger.info(f"  {db}: {n_mapped}/{len(df)} ({pct:.1f}%) mapped")

    return df


def check_compound_overlap(chembl_df: pd.DataFrame,
                           bindingdb_df: pd.DataFrame,
                           inchikey_col: str = 'inchikey') -> Dict:
    """
    Check compound overlap between ChEMBL and BindingDB datasets.

    Args:
        chembl_df: ChEMBL dataframe
        bindingdb_df: BindingDB dataframe
        inchikey_col: Name of InChIKey column

    Returns:
        Dictionary with overlap statistics

    Example:
        >>> stats = check_compound_overlap(chembl_mouse, bindingdb_mouse)
        >>> print(f"Overlap: {stats['overlap_count']} compounds")
    """
    chembl_keys = set(chembl_df[inchikey_col].dropna())
    bindingdb_keys = set(bindingdb_df[inchikey_col].dropna())

    overlap = chembl_keys & bindingdb_keys
    chembl_only = chembl_keys - bindingdb_keys
    bindingdb_only = bindingdb_keys - chembl_keys

    stats = {
        'chembl_total': len(chembl_keys),
        'bindingdb_total': len(bindingdb_keys),
        'overlap_count': len(overlap),
        'overlap_pct_chembl': 100 * len(overlap) / len(chembl_keys) if chembl_keys else 0,
        'overlap_pct_bindingdb': 100 * len(overlap) / len(bindingdb_keys) if bindingdb_keys else 0,
        'chembl_unique': len(chembl_only),
        'bindingdb_unique': len(bindingdb_only),
        'overlapping_inchikeys': list(overlap)
    }

    return stats
