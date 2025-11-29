"""
Graph conversion utilities for molecular data.

Converts RDKit molecules to PyTorch Geometric graph representations.
"""

import numpy as np
import torch
from torch_geometric.data import Data, Dataset
from rdkit import Chem
from rdkit.Chem import AllChem
from typing import List, Tuple, Optional
import pandas as pd


# Atom feature mapping
ATOM_FEATURES = {
    'atomic_num': list(range(1, 119)),  # All elements
    'degree': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'formal_charge': [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
    'chiral_tag': [0, 1, 2, 3],
    'num_Hs': [0, 1, 2, 3, 4, 5, 6, 7, 8],
    'hybridization': [
        Chem.rdchem.HybridizationType.S,
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
        Chem.rdchem.HybridizationType.UNSPECIFIED,
    ]
}


def one_hot_encoding(value, choices):
    """
    Create one-hot encoding for categorical features.

    Parameters:
    -----------
    value : any
        Value to encode
    choices : list
        List of possible choices

    Returns:
    --------
    list
        One-hot encoded vector
    """
    encoding = [0] * (len(choices) + 1)
    index = choices.index(value) if value in choices else -1
    encoding[index] = 1
    return encoding


def get_atom_features(atom):
    """
    Extract atom features for graph neural network.

    Parameters:
    -----------
    atom : rdkit.Chem.Atom
        RDKit atom object

    Returns:
    --------
    list
        Feature vector for atom
    """
    features = []

    # Atomic number (one-hot)
    features += one_hot_encoding(atom.GetAtomicNum(), ATOM_FEATURES['atomic_num'])

    # Degree (one-hot)
    features += one_hot_encoding(atom.GetDegree(), ATOM_FEATURES['degree'])

    # Formal charge (one-hot)
    features += one_hot_encoding(atom.GetFormalCharge(), ATOM_FEATURES['formal_charge'])

    # Chiral tag (one-hot)
    features += one_hot_encoding(int(atom.GetChiralTag()), ATOM_FEATURES['chiral_tag'])

    # Number of hydrogens (one-hot)
    features += one_hot_encoding(atom.GetTotalNumHs(), ATOM_FEATURES['num_Hs'])

    # Hybridization (one-hot)
    features += one_hot_encoding(atom.GetHybridization(), ATOM_FEATURES['hybridization'])

    # Aromaticity (binary)
    features.append(1 if atom.GetIsAromatic() else 0)

    # In ring (binary)
    features.append(1 if atom.IsInRing() else 0)

    return features


def get_bond_features(bond):
    """
    Extract bond features for graph neural network.

    Parameters:
    -----------
    bond : rdkit.Chem.Bond
        RDKit bond object

    Returns:
    --------
    list
        Feature vector for bond
    """
    bond_type_mapping = {
        Chem.rdchem.BondType.SINGLE: 0,
        Chem.rdchem.BondType.DOUBLE: 1,
        Chem.rdchem.BondType.TRIPLE: 2,
        Chem.rdchem.BondType.AROMATIC: 3,
    }

    features = []

    # Bond type (one-hot)
    bt = bond.GetBondType()
    features += one_hot_encoding(
        bond_type_mapping.get(bt, -1),
        list(range(4))
    )

    # Conjugation (binary)
    features.append(1 if bond.GetIsConjugated() else 0)

    # In ring (binary)
    features.append(1 if bond.IsInRing() else 0)

    # Stereo (one-hot)
    stereo_mapping = {
        Chem.rdchem.BondStereo.STEREONONE: 0,
        Chem.rdchem.BondStereo.STEREOANY: 1,
        Chem.rdchem.BondStereo.STEREOZ: 2,
        Chem.rdchem.BondStereo.STEREOE: 3,
    }
    features += one_hot_encoding(
        stereo_mapping.get(bond.GetStereo(), -1),
        list(range(4))
    )

    return features


def mol_to_graph(smiles: str, y: Optional[float] = None) -> Optional[Data]:
    """
    Convert SMILES string to PyTorch Geometric graph.

    Parameters:
    -----------
    smiles : str
        SMILES string
    y : float, optional
        Target value (pChEMBL)

    Returns:
    --------
    Data or None
        PyTorch Geometric Data object or None if invalid
    """
    try:
        # Parse SMILES
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # Add hydrogens for complete graph
        mol = Chem.AddHs(mol)

        # Get atom features
        atom_features = []
        for atom in mol.GetAtoms():
            atom_features.append(get_atom_features(atom))

        x = torch.tensor(atom_features, dtype=torch.float)

        # Get bond information (edges)
        edge_indices = []
        edge_features = []

        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()

            # Add both directions for undirected graph
            edge_indices.append([i, j])
            edge_indices.append([j, i])

            # Bond features (same for both directions)
            bond_feat = get_bond_features(bond)
            edge_features.append(bond_feat)
            edge_features.append(bond_feat)

        if len(edge_indices) == 0:
            # Single atom molecule - add self-loop
            edge_indices.append([0, 0])
            edge_features.append([0] * 12)  # Zero features

        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float)

        # Create Data object
        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            smiles=smiles
        )

        # Add target if provided
        if y is not None:
            data.y = torch.tensor([y], dtype=torch.float)

        return data

    except Exception as e:
        print(f"Error converting {smiles}: {e}")
        return None


def create_graph_dataset(df: pd.DataFrame,
                        smiles_col: str = 'SMILES',
                        target_col: Optional[str] = 'pChEMBL') -> List[Data]:
    """
    Create graph dataset from DataFrame.

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with SMILES and target
    smiles_col : str
        Column name for SMILES
    target_col : str, optional
        Column name for target values

    Returns:
    --------
    list
        List of PyTorch Geometric Data objects
    """
    graphs = []

    for idx, row in df.iterrows():
        smiles = row[smiles_col]
        y = row[target_col] if target_col and target_col in row else None

        graph = mol_to_graph(smiles, y)
        if graph is not None:
            graphs.append(graph)
        else:
            print(f"Skipping invalid SMILES at index {idx}: {smiles}")

    print(f"Created {len(graphs)} graphs from {len(df)} molecules")
    return graphs


class MoleculeGraphDataset(Dataset):
    """
    PyTorch Geometric Dataset for molecular graphs.
    """

    def __init__(self, graphs: List[Data]):
        """
        Initialize dataset.

        Parameters:
        -----------
        graphs : list
            List of PyTorch Geometric Data objects
        """
        super().__init__()
        self.graphs = graphs

    def len(self):
        return len(self.graphs)

    def get(self, idx):
        return self.graphs[idx]


def get_feature_dimensions():
    """
    Get dimensions of node and edge features.

    Returns:
    --------
    tuple
        (node_feature_dim, edge_feature_dim)
    """
    # Calculate dimensions based on one-hot encodings
    node_dim = (
        len(ATOM_FEATURES['atomic_num']) + 1 +  # Atomic number
        len(ATOM_FEATURES['degree']) + 1 +       # Degree
        len(ATOM_FEATURES['formal_charge']) + 1 + # Formal charge
        len(ATOM_FEATURES['chiral_tag']) + 1 +   # Chiral tag
        len(ATOM_FEATURES['num_Hs']) + 1 +       # Num Hs
        len(ATOM_FEATURES['hybridization']) + 1 + # Hybridization
        1 +  # Aromaticity
        1    # In ring
    )

    edge_dim = (
        5 +  # Bond type (4 types + unknown)
        1 +  # Conjugation
        1 +  # In ring
        5    # Stereo (4 types + unknown)
    )

    return node_dim, edge_dim


if __name__ == "__main__":
    # Test graph conversion
    test_smiles = [
        "CCO",  # Ethanol
        "c1ccccc1",  # Benzene
        "NCCc1ccccc1",  # Phenethylamine (TAAR1 ligand)
    ]

    print("Testing graph conversion...")
    node_dim, edge_dim = get_feature_dimensions()
    print(f"Node feature dimension: {node_dim}")
    print(f"Edge feature dimension: {edge_dim}")

    for smiles in test_smiles:
        graph = mol_to_graph(smiles, y=7.5)
        if graph:
            print(f"\n{smiles}:")
            print(f"  Nodes: {graph.x.shape}")
            print(f"  Edges: {graph.edge_index.shape}")
            print(f"  Edge features: {graph.edge_attr.shape}")
            print(f"  Target: {graph.y}")
