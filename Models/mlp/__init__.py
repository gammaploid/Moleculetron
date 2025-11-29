"""
Multi-Layer Perceptron models for TAAR1 QSAR.

This module implements MLP architectures for descriptor-based learning.
"""

from .mlp_model import MLPRegressor, DeepMLPRegressor

__all__ = ['MLPRegressor', 'DeepMLPRegressor']
