# Student Name: Hassan Almosa
# Student FAN: Alia0024
# File: chembl_utils_api.py
# Date: 28-11-2025
# Description: ChEMBL Cheminformatics Utilities API Wrapper - provides SMILES standardization and InChIKey generation.
# Usage: Import and call functions like standardize_smiles(), smiles_to_inchikey()
# Licence: MIT Licence

"""
ChEMBL Cheminformatics Utilities API Wrapper

Provides access to ChEMBL's standardization and structure conversion tools.
Use this for:
1. Standardizing molecules using ChEMBL's pipeline
2. Validating SMILES canonicalization
3. Generating InChIKeys that match ChEMBL database
4. Converting between structure formats

API Documentation:
https://chembl.gitbook.io/chembl-interface-documentation/web-services/cheminformatic-utils-web-services
https://www.ebi.ac.uk/chembl/api/utils/docs

WARNING: Network-dependent. Use RDKit for bulk processing, ChEMBL Utils for validation.
"""

import requests
import pandas as pd
import time
import logging
from typing import Dict, List, Optional, Tuple, Union

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ChEMBL Utils API base URL
CHEMBL_UTILS_BASE = "https://www.ebi.ac.uk/chembl/api/utils"


def standardize_smiles(smiles: str, retry_count: int = 3) -> Optional[Dict]:
    """
    Standardize SMILES using ChEMBL's standardization pipeline.

    This applies the same standardization rules that ChEMBL uses for their database.

    Args:
        smiles: Input SMILES string
        retry_count: Number of retries on failure

    Returns:
        Dictionary with:
        - 'standard_smiles': Standardized SMILES
        - 'canonical_smiles': Canonical SMILES
        - 'inchi': Standard InChI
        - 'inchikey': Standard InChIKey
        Returns None on error

    Example:
        >>> result = standardize_smiles('CC(=O)OC1=CC=CC=C1C(=O)O')
        >>> print(result['canonical_smiles'])
        >>> print(result['inchikey'])
    """
    url = f"{CHEMBL_UTILS_BASE}/standardize"

    for attempt in range(retry_count):
        try:
            response = requests.post(
                url,
                json={'smiles': smiles},
                headers={'Content-Type': 'application/json'},
                timeout=10
            )

            if response.status_code == 200:
                return response.json()
            else:
                logger.warning(f"Standardization failed (status {response.status_code}): {smiles}")
                return None

        except requests.exceptions.RequestException as e:
            logger.warning(f"Request failed (attempt {attempt+1}/{retry_count}): {e}")
            if attempt < retry_count - 1:
                time.sleep(1.0)

    return None


def smiles_to_inchikey(smiles: str, retry_count: int = 3) -> Optional[str]:
    """
    Convert SMILES to InChIKey using ChEMBL's standardization.

    Args:
        smiles: Input SMILES string
        retry_count: Number of retries on failure

    Returns:
        InChIKey string or None on error

    Example:
        >>> inchikey = smiles_to_inchikey('CC(=O)OC1=CC=CC=C1C(=O)O')
        >>> print(inchikey)
        'BSYNRYMUTXBXSQ-UHFFFAOYSA-N'
    """
    result = standardize_smiles(smiles, retry_count)
    return result.get('inchikey') if result else None


def get_canonical_smiles(smiles: str, retry_count: int = 3) -> Optional[str]:
    """
    Get canonical SMILES using ChEMBL's canonicalization.

    Args:
        smiles: Input SMILES string
        retry_count: Number of retries on failure

    Returns:
        Canonical SMILES string or None on error

    Example:
        >>> canonical = get_canonical_smiles('c1ccccc1C(=O)O')
        >>> print(canonical)
    """
    result = standardize_smiles(smiles, retry_count)
    return result.get('canonical_smiles') if result else None


def standardize_batch(smiles_list: List[str],
                      batch_size: int = 50,
                      delay: float = 1.0) -> pd.DataFrame:
    """
    Standardize multiple SMILES using ChEMBL's pipeline.

    Args:
        smiles_list: List of SMILES strings
        batch_size: Number to process before logging progress
        delay: Delay between batches (seconds)

    Returns:
        DataFrame with columns:
        - input_smiles: Original SMILES
        - standard_smiles: Standardized SMILES
        - canonical_smiles: Canonical SMILES
        - inchi: Standard InChI
        - inchikey: InChIKey
        - success: Boolean indicating if standardization succeeded

    Example:
        >>> smiles_list = ['CC(C)O', 'c1ccccc1', 'CCN']
        >>> results = standardize_batch(smiles_list)
        >>> print(results[['input_smiles', 'inchikey']])
    """
    results = []

    logger.info(f"Standardizing {len(smiles_list)} SMILES using ChEMBL Utils...")

    for i, smiles in enumerate(smiles_list):
        result = standardize_smiles(smiles)

        if result:
            record = {
                'input_smiles': smiles,
                'standard_smiles': result.get('standard_smiles'),
                'canonical_smiles': result.get('canonical_smiles'),
                'inchi': result.get('inchi'),
                'inchikey': result.get('inchikey'),
                'success': True
            }
        else:
            record = {
                'input_smiles': smiles,
                'standard_smiles': None,
                'canonical_smiles': None,
                'inchi': None,
                'inchikey': None,
                'success': False
            }

        results.append(record)

        # Progress logging and rate limiting
        if (i + 1) % batch_size == 0:
            logger.info(f"Processed {i + 1}/{len(smiles_list)} SMILES...")
            time.sleep(delay)

    df = pd.DataFrame(results)

    success_count = df['success'].sum()
    success_pct = 100 * success_count / len(df)
    logger.info(f"Standardization complete: {success_count}/{len(df)} ({success_pct:.1f}%) successful")

    return df


def compare_rdkit_vs_chembl(smiles: str, rdkit_canonical: str, rdkit_inchikey: str) -> Dict:
    """
    Compare RDKit canonicalization vs ChEMBL Utils standardization.

    Use this to validate that RDKit and ChEMBL produce consistent results.

    Args:
        smiles: Original SMILES
        rdkit_canonical: Canonical SMILES from RDKit
        rdkit_inchikey: InChIKey from RDKit

    Returns:
        Dictionary with comparison results:
        - smiles_match: Boolean
        - inchikey_match: Boolean
        - chembl_canonical: ChEMBL's canonical SMILES
        - chembl_inchikey: ChEMBL's InChIKey
        - rdkit_canonical: RDKit's canonical SMILES
        - rdkit_inchikey: RDKit's InChIKey

    Example:
        >>> comparison = compare_rdkit_vs_chembl(
        ...     'c1ccccc1C(=O)O',
        ...     'O=C(O)c1ccccc1',
        ...     'BSYNRYMUTXBXSQ-UHFFFAOYSA-N'
        ... )
        >>> print(f"InChIKey match: {comparison['inchikey_match']}")
    """
    chembl_result = standardize_smiles(smiles)

    if not chembl_result:
        return {
            'smiles_match': False,
            'inchikey_match': False,
            'chembl_canonical': None,
            'chembl_inchikey': None,
            'rdkit_canonical': rdkit_canonical,
            'rdkit_inchikey': rdkit_inchikey,
            'error': 'ChEMBL standardization failed'
        }

    chembl_canonical = chembl_result.get('canonical_smiles')
    chembl_inchikey = chembl_result.get('inchikey')

    return {
        'smiles_match': chembl_canonical == rdkit_canonical,
        'inchikey_match': chembl_inchikey == rdkit_inchikey,
        'chembl_canonical': chembl_canonical,
        'chembl_inchikey': chembl_inchikey,
        'rdkit_canonical': rdkit_canonical,
        'rdkit_inchikey': rdkit_inchikey
    }
