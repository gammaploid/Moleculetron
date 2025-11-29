#!/usr/bin/env python3
# ==============================================================================
# Student Name: Hassan Almosa
# Student FAN: Alia0024
# File: y_randomization.py
"""
Y-Randomization Validation Script
COMP3742 - TAAR1 QSAR Hybrid AI System

Validates that XGBoost model captures real signal by shuffling targets.
Expected: R² ≈ 0 after shuffling (random chance baseline)

Usage: python scripts/y_randomization.py
"""

import pickle
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from xgboost import XGBRegressor
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Load feature sets and prepare data"""
    base_path = Path(__file__).parent.parent

    # Load processed data
    data_path = base_path / "Data" / "processed" / "mouse_taar1_final.pkl"
    df = pd.read_pickle(data_path)

    # Get all numeric feature columns (exclude target and metadata)
    exclude_cols = ['pChEMBL', 'SMILES', 'InChI', 'InChIKey', 'Compound_ID',
                    'Species', 'Source', 'Assay_Type', 'Standard_Type',
                    'BEI', 'LLE', 'SEI', 'LE']  # Exclude circular features

    feature_cols = [c for c in df.columns if c not in exclude_cols
                    and df[c].dtype in ['float64', 'int64', 'float32', 'int32']]

    # Create pseudo feature_sets dict
    feature_sets = {
        'pruned': {'columns': feature_cols[:800]},  # Top 800
        'all': {'columns': feature_cols}
    }

    return df, feature_sets

def run_y_randomization(df, feature_cols, n_iterations=10, random_state=42):
    """
    Run y-randomization validation

    Args:
        df: DataFrame with features and target
        feature_cols: List of feature column names
        n_iterations: Number of randomization iterations
        random_state: Base random seed

    Returns:
        dict with original and randomized R² scores
    """
    np.random.seed(random_state)

    # Prepare data
    X = df[feature_cols].values
    y = df['pChEMBL'].values

    # Handle missing values
    X = np.nan_to_num(X, nan=0.0)

    # Train original model with cross-validation
    print("Training original model...")
    model = XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=random_state,
        n_jobs=-1,
        verbosity=0
    )

    original_scores = cross_val_score(model, X, y, cv=5, scoring='r2')
    original_r2 = np.mean(original_scores)
    original_std = np.std(original_scores)

    print(f"Original R² (5-fold CV): {original_r2:.4f} ± {original_std:.4f}")

    # Y-randomization
    print(f"\nRunning {n_iterations} y-randomization iterations...")
    randomized_r2_scores = []

    for i in range(n_iterations):
        y_shuffled = np.random.permutation(y)

        model_rand = XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_state + i,
            n_jobs=-1,
            verbosity=0
        )

        rand_scores = cross_val_score(model_rand, X, y_shuffled, cv=5, scoring='r2')
        rand_r2 = np.mean(rand_scores)
        randomized_r2_scores.append(rand_r2)
        print(f"  Iteration {i+1}: R² = {rand_r2:.4f}")

    mean_rand_r2 = np.mean(randomized_r2_scores)
    std_rand_r2 = np.std(randomized_r2_scores)

    # Results
    results = {
        'original_r2': float(original_r2),
        'original_std': float(original_std),
        'randomized_r2_mean': float(mean_rand_r2),
        'randomized_r2_std': float(std_rand_r2),
        'randomized_r2_scores': [float(x) for x in randomized_r2_scores],
        'n_iterations': n_iterations,
        'n_features': len(feature_cols),
        'n_samples': len(y),
        'validation': 'PASSED' if original_r2 > mean_rand_r2 + 2*std_rand_r2 else 'WARNING'
    }

    return results

def main():
    print("=" * 60)
    print("Y-RANDOMIZATION VALIDATION")
    print("TAAR1 QSAR - XGBoost with Top 800 Features")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    df, feature_sets = load_data()

    # Get pruned features
    pruned_features = feature_sets['pruned']['columns']
    print(f"Using {len(pruned_features)} pruned features")

    # Filter to available features
    available_features = [f for f in pruned_features if f in df.columns]
    print(f"Available features: {len(available_features)}")

    # Run y-randomization
    results = run_y_randomization(df, available_features, n_iterations=10)

    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Original Model R²:     {results['original_r2']:.4f} ± {results['original_std']:.4f}")
    print(f"Randomized Mean R²:    {results['randomized_r2_mean']:.4f} ± {results['randomized_r2_std']:.4f}")
    print(f"Validation Status:     {results['validation']}")
    print("=" * 60)

    if results['validation'] == 'PASSED':
        print("\n✅ Y-randomization PASSED: Model captures real signal")
        print(f"   Original R² ({results['original_r2']:.4f}) >> Randomized R² ({results['randomized_r2_mean']:.4f})")
    else:
        print("\n⚠️  Y-randomization WARNING: Results may indicate chance correlation")

    # Save results
    base_path = Path(__file__).parent.parent
    results_path = base_path / "Results" / "y_randomization_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    return results

if __name__ == "__main__":
    results = main()
