"""
Graph Neural Network models for TAAR1 QSAR.

This module implements GNN architectures for molecular property prediction:
- GCN (Graph Convolutional Networks)
- GAT (Graph Attention Networks)
- MPNN (Message Passing Neural Networks)
"""

from .graph_utils import mol_to_graph, create_graph_dataset, get_feature_dimensions
from .gcn_model import GCNRegressor
from .gat_model import GATRegressor
from .mpnn_model import MPNNRegressor

__all__ = [
    'mol_to_graph',
    'create_graph_dataset',
    'get_feature_dimensions',
    'GCNRegressor',
    'GATRegressor',
    'MPNNRegressor'
]
