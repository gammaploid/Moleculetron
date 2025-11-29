"""
Multi-Layer Perceptron for molecular property prediction.

Implements MLP architecture for descriptor-based TAAR1 QSAR modeling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class MLPRegressor(nn.Module):
    """
    Multi-Layer Perceptron for regression.

    Architecture:
    - Multiple fully connected layers with BatchNorm and Dropout
    - Residual connections for deep networks
    - Flexible architecture specification
    """

    def __init__(self,
                 input_dim: int,
                 hidden_dims: List[int] = [512, 256, 128],
                 dropout: float = 0.3,
                 use_residual: bool = True,
                 use_batch_norm: bool = True):
        """
        Initialize MLP model.

        Parameters:
        -----------
        input_dim : int
            Input feature dimension
        hidden_dims : list
            List of hidden layer dimensions
        dropout : float
            Dropout probability
        use_residual : bool
            Use residual connections
        use_batch_norm : bool
            Use batch normalization
        """
        super(MLPRegressor, self).__init__()

        self.use_residual = use_residual
        self.use_batch_norm = use_batch_norm

        # Build layers
        self.layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList() if use_batch_norm else None
        self.dropouts = nn.ModuleList()

        # Input layer
        dims = [input_dim] + hidden_dims

        for i in range(len(dims) - 1):
            self.layers.append(nn.Linear(dims[i], dims[i + 1]))

            if use_batch_norm:
                self.batch_norms.append(nn.BatchNorm1d(dims[i + 1]))

            self.dropouts.append(nn.Dropout(dropout))

        # Output layer
        self.output_layer = nn.Linear(hidden_dims[-1], 1)

        # Residual connections (only for same-sized layers)
        if use_residual:
            self.residual_indices = []
            for i in range(len(dims) - 2):
                if dims[i] == dims[i + 1]:
                    self.residual_indices.append(i)

    def forward(self, x):
        """
        Forward pass.

        Parameters:
        -----------
        x : torch.Tensor
            Input features (batch_size, input_dim)

        Returns:
        --------
        torch.Tensor
            Predicted values (batch_size,)
        """
        # Pass through hidden layers
        for i, layer in enumerate(self.layers):
            identity = x

            x = layer(x)

            if self.use_batch_norm:
                x = self.batch_norms[i](x)

            x = F.relu(x)
            x = self.dropouts[i](x)

            # Add residual connection if dimensions match
            if self.use_residual and i in self.residual_indices:
                x = x + identity

        # Output layer
        x = self.output_layer(x)

        return x.squeeze()

    def predict(self, x):
        """
        Make predictions (inference mode).

        Parameters:
        -----------
        x : torch.Tensor
            Input features

        Returns:
        --------
        torch.Tensor
            Predicted values
        """
        self.eval()
        with torch.no_grad():
            return self.forward(x)


class DeepMLPRegressor(nn.Module):
    """
    Deep MLP with more advanced architecture.

    Features:
    - Highway connections
    - Layer normalization
    - Learnable skip connections
    """

    def __init__(self,
                 input_dim: int,
                 hidden_dim: int = 256,
                 num_layers: int = 6,
                 dropout: float = 0.3):
        """
        Initialize Deep MLP.

        Parameters:
        -----------
        input_dim : int
            Input feature dimension
        hidden_dim : int
            Hidden layer dimension (same for all layers)
        num_layers : int
            Number of hidden layers
        dropout : float
            Dropout probability
        """
        super(DeepMLPRegressor, self).__init__()

        # Input projection
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)

        # Hidden layers with highway connections
        self.layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        self.highway_gates = nn.ModuleList()

        for _ in range(num_layers):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
            self.layer_norms.append(nn.LayerNorm(hidden_dim))
            self.highway_gates.append(nn.Linear(hidden_dim, hidden_dim))

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Output
        self.output_layer = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        """
        Forward pass with highway connections.

        Parameters:
        -----------
        x : torch.Tensor
            Input features

        Returns:
        --------
        torch.Tensor
            Predicted values
        """
        # Input projection
        x = self.input_layer(x)
        x = self.input_norm(x)
        x = F.relu(x)
        x = self.dropout(x)

        # Hidden layers with highway connections
        for layer, norm, gate in zip(self.layers, self.layer_norms, self.highway_gates):
            # Transform
            h = layer(x)
            h = norm(h)
            h = F.relu(h)

            # Highway gate
            t = torch.sigmoid(gate(x))

            # Highway connection: t * h + (1-t) * x
            x = t * h + (1 - t) * x
            x = self.dropout(x)

        # Output
        x = self.output_layer(x)

        return x.squeeze()

    def predict(self, x):
        """Make predictions."""
        self.eval()
        with torch.no_grad():
            return self.forward(x)


if __name__ == "__main__":
    # Test models
    input_dim = 1408  # TAAR1 feature dimension
    batch_size = 32

    # Test MLP
    mlp = MLPRegressor(
        input_dim=input_dim,
        hidden_dims=[512, 256, 128],
        dropout=0.3
    )

    print("MLP Model:")
    print(f"  Parameters: {sum(p.numel() for p in mlp.parameters()):,}")

    x = torch.randn(batch_size, input_dim)
    pred = mlp.predict(x)
    print(f"  Output shape: {pred.shape}")

    # Test Deep MLP
    deep_mlp = DeepMLPRegressor(
        input_dim=input_dim,
        hidden_dim=256,
        num_layers=6,
        dropout=0.3
    )

    print("\nDeep MLP Model:")
    print(f"  Parameters: {sum(p.numel() for p in deep_mlp.parameters()):,}")

    pred = deep_mlp.predict(x)
    print(f"  Output shape: {pred.shape}")
