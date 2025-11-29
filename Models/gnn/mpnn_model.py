"""
Message Passing Neural Network for molecular property prediction.

Implements MPNN architecture for TAAR1 QSAR modeling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv, global_mean_pool, global_max_pool


class MPNNRegressor(nn.Module):
    """
    Message Passing Neural Network for regression.

    Architecture:
    - Edge-conditioned message passing
    - Global mean/max pooling
    - Fully connected layers for prediction
    """

    def __init__(self,
                 node_feature_dim: int,
                 edge_feature_dim: int,
                 hidden_dim: int = 128,
                 num_layers: int = 3,
                 dropout: float = 0.2,
                 pool_type: str = 'mean'):
        """
        Initialize MPNN model.

        Parameters:
        -----------
        node_feature_dim : int
            Dimension of input node features
        edge_feature_dim : int
            Dimension of edge features
        hidden_dim : int
            Hidden layer dimension
        num_layers : int
            Number of message passing layers
        dropout : float
            Dropout probability
        pool_type : str
            Pooling type ('mean', 'max', or 'both')
        """
        super(MPNNRegressor, self).__init__()

        self.num_layers = num_layers
        self.dropout = dropout
        self.pool_type = pool_type

        # Initial node feature projection to hidden_dim
        self.node_encoder = nn.Linear(node_feature_dim, hidden_dim)

        # Message passing layers
        self.convs = nn.ModuleList()

        # Edge networks (map edge features to message weights)
        for i in range(num_layers):
            # All layers now use hidden_dim since we project node features first
            in_dim = hidden_dim

            # Edge network: edge_features -> weight matrix
            edge_nn = nn.Sequential(
                nn.Linear(edge_feature_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, in_dim * hidden_dim)
            )

            self.convs.append(NNConv(in_dim, hidden_dim, edge_nn, aggr='add'))

        # Batch normalization
        self.batch_norms = nn.ModuleList()
        for _ in range(num_layers):
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        # GRU for update (like original MPNN paper)
        self.gru = nn.GRU(hidden_dim, hidden_dim)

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
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch

        # Initial embedding - project node features to hidden_dim
        h = self.node_encoder(x)

        # Message passing
        for i in range(self.num_layers):
            # Message passing
            m = self.convs[i](h, edge_index, edge_attr)
            m = self.batch_norms[i](m)
            m = F.relu(m)

            # GRU update
            h = h.unsqueeze(0)  # Add time dimension
            m = m.unsqueeze(0)
            h, _ = self.gru(m, h)
            h = h.squeeze(0)  # Remove time dimension

            h = self.dropout_layer(h)

        # Global pooling
        if self.pool_type == 'mean':
            x = global_mean_pool(h, batch)
        elif self.pool_type == 'max':
            x = global_max_pool(h, batch)
        elif self.pool_type == 'both':
            x_mean = global_mean_pool(h, batch)
            x_max = global_max_pool(h, batch)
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

    node_dim, edge_dim = get_feature_dimensions()
    model = MPNNRegressor(
        node_feature_dim=node_dim,
        edge_feature_dim=edge_dim,
        hidden_dim=64,
        num_layers=3
    )

    print(f"MPNN Model:")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test forward pass
    test_smiles = "NCCc1ccccc1"  # Phenethylamine
    graph = mol_to_graph(test_smiles, y=7.5)

    if graph:
        graph.batch = torch.zeros(graph.x.shape[0], dtype=torch.long)
        pred = model.predict(graph)
        print(f"  Test prediction: {pred.item():.3f}")
