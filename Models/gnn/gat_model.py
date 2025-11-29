"""
Graph Attention Network for molecular property prediction.

Implements GAT architecture with multi-head attention for TAAR1 QSAR.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool


class GATRegressor(nn.Module):
    """
    Graph Attention Network for regression.

    Architecture:
    - Multiple GAT layers with multi-head attention
    - Global mean/max pooling
    - Fully connected layers for prediction
    """

    def __init__(self,
                 node_feature_dim: int,
                 hidden_dim: int = 128,
                 num_layers: int = 3,
                 num_heads: int = 4,
                 dropout: float = 0.2,
                 pool_type: str = 'mean'):
        """
        Initialize GAT model.

        Parameters:
        -----------
        node_feature_dim : int
            Dimension of input node features
        hidden_dim : int
            Hidden layer dimension (per head)
        num_layers : int
            Number of GAT layers
        num_heads : int
            Number of attention heads
        dropout : float
            Dropout probability
        pool_type : str
            Pooling type ('mean', 'max', or 'both')
        """
        super(GATRegressor, self).__init__()

        self.num_layers = num_layers
        self.dropout = dropout
        self.pool_type = pool_type

        # GAT layers
        self.convs = nn.ModuleList()

        # First layer
        self.convs.append(
            GATConv(node_feature_dim, hidden_dim, heads=num_heads, dropout=dropout)
        )

        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(
                GATConv(hidden_dim * num_heads, hidden_dim, heads=num_heads, dropout=dropout)
            )

        # Last layer (single head)
        self.convs.append(
            GATConv(hidden_dim * num_heads, hidden_dim, heads=1, concat=False, dropout=dropout)
        )

        # Batch normalization
        self.batch_norms = nn.ModuleList()
        for i in range(num_layers - 1):
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim * num_heads))
        self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        # Fully connected layers
        fc_input_dim = hidden_dim * 2 if pool_type == 'both' else hidden_dim

        self.fc1 = nn.Linear(fc_input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, 1)

        # Dropout
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, data):
        """
        Forward pass.

        Parameters:
        -----------
        data : torch_geometric.data.Data
            Graph data

        Returns:
        --------
        torch.Tensor
            Predicted values
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # GAT layers
        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index)
            x = self.batch_norms[i](x)
            x = F.elu(x)
            x = self.dropout_layer(x)

        # Global pooling
        if self.pool_type == 'mean':
            x = global_mean_pool(x, batch)
        elif self.pool_type == 'max':
            x = global_max_pool(x, batch)
        elif self.pool_type == 'both':
            x_mean = global_mean_pool(x, batch)
            x_max = global_max_pool(x, batch)
            x = torch.cat([x_mean, x_max], dim=1)

        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout_layer(x)
        x = F.relu(self.fc2(x))
        x = self.dropout_layer(x)
        x = self.fc3(x)

        return x.squeeze()

    def predict(self, data):
        """
        Make predictions (inference mode).

        Parameters:
        -----------
        data : torch_geometric.data.Data
            Graph data

        Returns:
        --------
        torch.Tensor
            Predicted values
        """
        self.eval()
        with torch.no_grad():
            return self.forward(data)


if __name__ == "__main__":
    # Test model
    from graph_utils import mol_to_graph, get_feature_dimensions

    node_dim, _ = get_feature_dimensions()
    model = GATRegressor(
        node_feature_dim=node_dim,
        hidden_dim=64,
        num_layers=3,
        num_heads=4
    )

    print(f"GAT Model:")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test forward pass
    test_smiles = "NCCc1ccccc1"  # Phenethylamine
    graph = mol_to_graph(test_smiles, y=7.5)

    if graph:
        graph.batch = torch.zeros(graph.x.shape[0], dtype=torch.long)
        pred = model.predict(graph)
        print(f"  Test prediction: {pred.item():.3f}")
