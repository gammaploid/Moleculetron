#!/usr/bin/env python3
# ==============================================================================
# Student Name: Hassan Almosa
# Student FAN: Alia0024
# File: train_models.py
# Date: 21-11-2025
# Description: Training script for TAAR1 QSAR models (RF, XGBoost, SVR, MLP).
#              Implements scaffold splitting for evaluation.
# ==============================================================================
"""
TAAR1 Baseline Model Training Script
Adapted from Notebook 05 for COMP3742 Assignment 2

This script trains baseline ML models (Random Forest, XGBoost, SVR) on the
processed TAAR1 dataset and saves them for hybrid AI integration.
"""

import os
import sys
import warnings
from pathlib import Path
from datetime import datetime
import json
import pickle

warnings.filterwarnings('ignore')

# Data science imports
import pandas as pd
import numpy as np
from scipy import stats

# Machine learning imports
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import RobustScaler

# XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    print("⚠️  XGBoost not available")
    XGBOOST_AVAILABLE = False

# RDKit for scaffold splitting
try:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDKIT_AVAILABLE = True
except ImportError:
    print("⚠️  RDKit not available - using random split")
    RDKIT_AVAILABLE = False

# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'Data'
PROCESSED_DIR = DATA_DIR / 'processed'
MODELS_DIR = PROJECT_ROOT / 'Source' / 'models'
MODELS_DIR.mkdir(exist_ok=True)

print("="*70)
print("TAAR1 BASELINE MODEL TRAINING")
print("="*70)
print(f"Project root: {PROJECT_ROOT}")
print(f"Data directory: {PROCESSED_DIR}")
print(f"Models directory: {MODELS_DIR}")
print()


def prepare_ml_features(df, target_col='pChEMBL'):
    """
    Prepare features for machine learning.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataset
    target_col : str
        Target column name (default: 'pChEMBL')

    Returns:
    --------
    tuple : (X, y, feature_names)
    """
    print(f"Preparing ML features with target: {target_col}...")

    # Select numeric features (exclude metadata and SMILES)
    exclude_cols = [
        'canonical_smiles', 'smiles', 'SMILES', 'compound_id', 'target_id',
        'data_source', 'fetch_timestamp', 'integration_timestamp',
        'record_id', 'activity_class', target_col, 'pIC50', 'pChEMBL',
        'standard_value', 'standard_units', 'standard_type',
        'ChEMBL_ID', 'chembl_id', 'inchi', 'inchi_key'
    ]

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]

    print(f"  Selected {len(feature_cols)} features for ML")

    # Extract features and target
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    print(f"  Initial shape: X={X.shape}, y={y.shape}")

    # Handle missing values
    missing_mask = X.isnull().any(axis=1) | y.isnull()
    if missing_mask.sum() > 0:
        print(f"  Removing {missing_mask.sum()} rows with missing values")
        X = X[~missing_mask]
        y = y[~missing_mask]

    # Remove constant features
    constant_features = [col for col in X.columns if X[col].nunique() <= 1]
    if constant_features:
        print(f"  Removing {len(constant_features)} constant features")
        X = X.drop(columns=constant_features)

    # Remove highly correlated features (correlation > 0.95)
    print("  Checking for highly correlated features...")
    corr_matrix = X.corr().abs()
    upper_tri = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    highly_corr_features = [column for column in upper_tri.columns
                           if any(upper_tri[column] > 0.95)]

    if highly_corr_features:
        print(f"  Removing {len(highly_corr_features)} highly correlated features")
        X = X.drop(columns=highly_corr_features)

    print(f"✅ Final feature matrix: X={X.shape}, y={y.shape}")

    return X, y, X.columns.tolist()


def scaffold_split(df, smiles_col='canonical_smiles', test_size=0.2, random_state=42):
    """
    Perform scaffold-based train-test split for QSAR validation.

    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with SMILES
    smiles_col : str
        SMILES column name
    test_size : float
        Fraction for test set
    random_state : int
        Random seed

    Returns:
    --------
    tuple : (train_indices, test_indices)
    """
    print("Performing scaffold-based train-test split...")

    # Find SMILES column
    smiles_columns = ['canonical_smiles', 'SMILES', 'smiles']
    found_smiles_col = None
    for col in smiles_columns:
        if col in df.columns:
            found_smiles_col = col
            break

    use_scaffold = RDKIT_AVAILABLE and found_smiles_col is not None

    if found_smiles_col is None:
        print("⚠️  No SMILES column found - using random split")

    if use_scaffold:
        # Generate scaffolds
        scaffolds = {}
        for idx, smiles in enumerate(df[found_smiles_col]):
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol:
                    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
                    if scaffold not in scaffolds:
                        scaffolds[scaffold] = []
                    scaffolds[scaffold].append(idx)
                else:
                    if 'invalid' not in scaffolds:
                        scaffolds['invalid'] = []
                    scaffolds['invalid'].append(idx)
            except Exception:
                if 'error' not in scaffolds:
                    scaffolds['error'] = []
                scaffolds['error'].append(idx)

        # Sort scaffolds by size (largest first)
        sorted_scaffolds = sorted(scaffolds.items(), key=lambda x: len(x[1]), reverse=True)

        # Assign scaffolds to train/test to achieve desired split
        train_indices = []
        test_indices = []

        target_test_size = int(len(df) * test_size)

        for scaffold, indices in sorted_scaffolds:
            if len(test_indices) + len(indices) <= target_test_size:
                test_indices.extend(indices)
            else:
                train_indices.extend(indices)

        print(f"  Training set: {len(train_indices)} compounds")
        print(f"  Test set: {len(test_indices)} compounds")
        print(f"  Unique scaffolds: {len(scaffolds)}")

        return train_indices, test_indices
    else:
        # Random split fallback
        print("  Using random split (RDKit unavailable or no SMILES)")
        indices = np.arange(len(df))
        np.random.seed(random_state)
        np.random.shuffle(indices)

        split_idx = int(len(indices) * (1 - test_size))
        return indices[:split_idx].tolist(), indices[split_idx:].tolist()


def evaluate_model(model, X_train, y_train, X_test, y_test, model_name):
    """
    Evaluate model performance.

    Parameters:
    -----------
    model : sklearn estimator
        Trained model
    X_train, y_train : arrays
        Training data
    X_test, y_test : arrays
        Test data
    model_name : str
        Model name for reporting

    Returns:
    --------
    dict : Performance metrics
    """
    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Calculate metrics
    metrics = {
        'model_name': model_name,
        'train_r2': float(r2_score(y_train, y_train_pred)),
        'test_r2': float(r2_score(y_test, y_test_pred)),
        'train_rmse': float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
        'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_test_pred))),
        'train_mae': float(mean_absolute_error(y_train, y_train_pred)),
        'test_mae': float(mean_absolute_error(y_test, y_test_pred))
    }

    # Cross-validation on training set
    print(f"  Running 5-fold cross-validation for {model_name}...")
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    metrics['cv_r2_mean'] = float(cv_scores.mean())
    metrics['cv_r2_std'] = float(cv_scores.std())

    # Q² (cross-validated R²)
    metrics['q2'] = metrics['cv_r2_mean']

    return metrics


def train_baseline_models(X_train, y_train, X_test, y_test):
    """
    Train baseline machine learning models.

    Returns:
    --------
    tuple : (models, results)
    """
    print("\n" + "="*70)
    print("TRAINING BASELINE MODELS")
    print("="*70)

    models = {}
    results = {}

    # Random Forest
    print("\n[1/3] Training Random Forest...")
    rf_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    models['random_forest'] = rf_model
    results['random_forest'] = evaluate_model(
        rf_model, X_train, y_train, X_test, y_test, 'Random Forest')

    # Support Vector Regression
    print("\n[2/3] Training Support Vector Regression...")
    svr_model = SVR(
        kernel='rbf',
        C=1.0,
        gamma='scale',
        epsilon=0.1
    )
    svr_model.fit(X_train, y_train)
    models['svr'] = svr_model
    results['svr'] = evaluate_model(
        svr_model, X_train, y_train, X_test, y_test, 'SVR')

    # XGBoost (if available)
    if XGBOOST_AVAILABLE:
        print("\n[3/3] Training XGBoost...")
        xgb_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
        xgb_model.fit(X_train, y_train)
        models['xgboost'] = xgb_model
        results['xgboost'] = evaluate_model(
            xgb_model, X_train, y_train, X_test, y_test, 'XGBoost')
    else:
        print("\n[3/3] XGBoost unavailable - skipping")

    return models, results


def analyze_feature_importance(models, feature_names, top_n=15):
    """
    Analyze and save feature importance from trained models.

    Returns:
    --------
    dict : Feature importance scores
    """
    print("\nAnalyzing feature importance...")

    importance_data = {}

    # Random Forest feature importance
    if 'random_forest' in models:
        rf_importance = models['random_forest'].feature_importances_
        importance_data['random_forest'] = dict(zip(feature_names, rf_importance.tolist()))

    # XGBoost feature importance
    if 'xgboost' in models:
        xgb_importance = models['xgboost'].feature_importances_
        importance_data['xgboost'] = dict(zip(feature_names, xgb_importance.tolist()))

    # Print top features
    for model_name, importance in importance_data.items():
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        print(f"\nTop {top_n} features for {model_name}:")
        for i, (feature, score) in enumerate(sorted_features[:top_n], 1):
            print(f"  {i:2d}. {feature}: {score:.4f}")

    return importance_data


def main():
    """Main training pipeline."""

    # Load processed data
    data_file = PROCESSED_DIR / 'mouse_taar1_final.pkl'

    if not data_file.exists():
        print(f"❌ Data file not found: {data_file}")
        print("   Please run Notebook 04 (feature engineering) first.")
        sys.exit(1)

    print(f"Loading data from: {data_file}")
    data = pd.read_pickle(data_file)
    print(f"✅ Loaded dataset: {data.shape}")

    # Check for target column
    target_col = None
    if 'pChEMBL' in data.columns:
        target_col = 'pChEMBL'
    elif 'pIC50' in data.columns:
        target_col = 'pIC50'
    else:
        print("❌ No target column found (expected 'pChEMBL' or 'pIC50')")
        print(f"   Available columns: {data.columns.tolist()[:10]}...")
        sys.exit(1)

    print(f"Using target column: {target_col}")
    print(f"  Range: {data[target_col].min():.2f} - {data[target_col].max():.2f}")
    print(f"  Mean ± SD: {data[target_col].mean():.2f} ± {data[target_col].std():.2f}")

    # Prepare features
    X, y, feature_names = prepare_ml_features(data, target_col=target_col)

    # Scaffold-based train-test split
    train_idx, test_idx = scaffold_split(data.iloc[X.index])

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    print(f"\n📊 Dataset split:")
    print(f"  Training: {X_train.shape[0]} compounds, {X_train.shape[1]} features")
    print(f"  Test: {X_test.shape[0]} compounds, {X_test.shape[1]} features")
    print(f"  Train {target_col}: {y_train.mean():.2f} ± {y_train.std():.2f}")
    print(f"  Test {target_col}: {y_test.mean():.2f} ± {y_test.std():.2f}")

    # Feature scaling
    print("\nScaling features with RobustScaler...")
    scaler = RobustScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
    print("✅ Feature scaling complete")

    # Train models
    baseline_models, baseline_results = train_baseline_models(
        X_train_scaled, y_train, X_test_scaled, y_test)

    # Analyze feature importance
    feature_importance = analyze_feature_importance(baseline_models, feature_names)

    # Display results
    print("\n" + "="*70)
    print("BASELINE MODEL PERFORMANCE SUMMARY")
    print("="*70)

    for model_name, metrics in baseline_results.items():
        print(f"\n{metrics['model_name']}:")
        print(f"  Train R²: {metrics['train_r2']:.3f}")
        print(f"  Test R²:  {metrics['test_r2']:.3f}")
        print(f"  Test RMSE: {metrics['test_rmse']:.3f}")
        print(f"  Q² (CV):  {metrics['q2']:.3f} ± {metrics['cv_r2_std']:.3f}")

    # Save models and results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    # Save models
    models_file = MODELS_DIR / f'baseline_models_{timestamp}.pkl'
    with open(models_file, 'wb') as f:
        pickle.dump({
            'models': baseline_models,
            'scaler': scaler,
            'feature_names': feature_names,
            'results': baseline_results,
            'target_column': target_col
        }, f)

    # Save results as JSON
    results_file = MODELS_DIR / f'baseline_results_{timestamp}.json'
    with open(results_file, 'w') as f:
        json.dump(baseline_results, f, indent=2)

    # Save feature importance
    importance_file = MODELS_DIR / f'feature_importance_{timestamp}.json'
    with open(importance_file, 'w') as f:
        json.dump(feature_importance, f, indent=2)

    # Create latest symlink/copy
    latest_models = MODELS_DIR / 'baseline_models_latest.pkl'
    if latest_models.exists():
        latest_models.unlink()

    try:
        latest_models.symlink_to(models_file.name)
    except (OSError, NotImplementedError):
        import shutil
        shutil.copy2(models_file, latest_models)

    print("\n" + "="*70)
    print("✅ TRAINING COMPLETE")
    print("="*70)
    print(f"📁 Models saved: {models_file.name}")
    print(f"📁 Results saved: {results_file.name}")
    print(f"📁 Feature importance: {importance_file.name}")
    print(f"📁 Latest models: {latest_models.name}")
    print("="*70)

    print("\n📋 Next steps for COMP3742 A2:")
    print("  1. ✅ Baseline models trained")
    print("  2. ⏳ Create Prolog knowledge base (drug_discovery_rules.pl)")
    print("  3. ⏳ Build hybrid integration (hybrid_taar1.py)")
    print("  4. ⏳ Create demo script")
    print("  5. ⏳ Write technical report")
    print("  6. ⏳ Record video demonstration")
    print("  7. ⏳ Package submission\n")


if __name__ == "__main__":
    main()
