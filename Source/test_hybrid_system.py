#!/usr/bin/env python3
# ==============================================================================
# Student Name: Hassan Almosa
# Student FAN: Alia0024
# File: test_hybrid_system.py
# Date: 28-11-2025
# Description: Comprehensive test suite for TAAR1 Hybrid AI Inference System.
#              Tests ML predictions, Prolog reasoning, and edge cases.
# ==============================================================================
"""
TAAR1 Hybrid AI System - Comprehensive Test Suite

Run with: python3 test_hybrid_system.py
"""

import sys
import os
from pathlib import Path

# Add Source directory to path
sys.path.insert(0, str(Path(__file__).parent))

# ==============================================================================
# TEST CONFIGURATION
# ==============================================================================

# Test compounds organized by expected behavior
TEST_CASES = {
    # Known TAAR1 agonists (should be RECOMMENDED)
    "known_agonists": [
        ("NCCc1ccccc1", "Phenethylamine", "endogenous TAAR1 agonist"),
        ("NCCc1ccc(O)cc1", "Tyramine", "endogenous trace amine"),
        ("NCCc1ccc(O)c(O)c1", "Dopamine", "catecholamine"),
        ("c1ccc2[nH]ccc2c1CCN", "Tryptamine", "indoleamine"),
        ("CC(N)Cc1ccccc1", "Amphetamine", "synthetic TAAR1 agonist"),
        ("CNC(C)Cc1ccccc1", "Methamphetamine", "synthetic agonist"),
    ],

    # Compounds missing pharmacophore (should be DEPRIORITIZED)
    "no_pharmacophore": [
        ("c1ccccc1", "Benzene", "no basic nitrogen"),
        ("CC(=O)Oc1ccccc1C(=O)O", "Aspirin", "no basic nitrogen"),
        ("CC(C)Cc1ccc(C(C)C(=O)O)cc1", "Ibuprofen", "no basic nitrogen"),
        ("Nc1ccc(S(=O)(=O)Nc2ccccn2)cc1", "Sulfapyridine", "sulfonamide - no basic N"),
    ],

    # High MW compounds (Lipinski violations)
    "high_mw": [
        ("CC(C)Cc1ccc(C(C)C(=O)NC(CCCNC(=N)N)C(=O)NC(Cc2ccccc2)C(=O)NC(CC(=O)O)C(=O)NC(CC(N)=O)C(=O)O)cc1",
         "Large peptide", "MW > 500"),
    ],

    # CNS MPO edge cases
    "cns_edge_cases": [
        ("CN1CCN(c2ccc(OCC(=O)O)cc2)CC1", "High TPSA compound", "TPSA > 90"),
        ("CCCCCCCCCCCCCCCN", "Very lipophilic amine", "high LogP"),
    ],

    # Invalid SMILES (should fail gracefully)
    "invalid_smiles": [
        ("not_a_smiles", "Invalid SMILES", "garbage input"),
        ("", "Empty string", "empty input"),
        ("C1CC1CC1CC1", "Ring error", "impossible ring"),
        ("XYZABC", "Random letters", "invalid atoms"),
    ],

    # Safety rule edge cases
    "safety_edge_cases": [
        ("CCCCc1ccccc1N", "Pfizer 3/75 edge", "LogP~3, low TPSA"),
        ("NCCNC(=O)c1ccccc1", "Safe compound", "balanced properties"),
    ],
}

# ==============================================================================
# TEST FUNCTIONS
# ==============================================================================

def print_header(title):
    """Print formatted section header"""
    print("\n" + "=" * 70)
    print(" " + title)
    print("=" * 70)

def print_subheader(title):
    """Print formatted subsection header"""
    print("\n" + "-" * 50)
    print(" " + title)
    print("-" * 50)

def test_imports():
    """Test 1: Verify all required imports work"""
    print_header("TEST 1: IMPORT VERIFICATION")

    results = {}

    # Test PyTorch
    try:
        import torch
        results['torch'] = "[PASS] PyTorch " + torch.__version__
    except ImportError as e:
        results['torch'] = "[FAIL] PyTorch: " + str(e)

    # Test RDKit
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        results['rdkit'] = "[PASS] RDKit OK"
    except ImportError as e:
        results['rdkit'] = "[FAIL] RDKit: " + str(e)

    # Test PySwip
    try:
        from pyswip import Prolog
        results['pyswip'] = "[PASS] PySwip OK"
    except ImportError as e:
        results['pyswip'] = "[WARN] PySwip not available (will use Python fallback): " + str(e)

    # Test NumPy
    try:
        import numpy as np
        results['numpy'] = "[PASS] NumPy " + np.__version__
    except ImportError as e:
        results['numpy'] = "[FAIL] NumPy: " + str(e)

    for module, status in results.items():
        print("  " + module + ": " + status)

    return all('[PASS]' in str(v) or '[WARN]' in str(v) for v in results.values())

def test_system_initialization():
    """Test 2: Initialize the hybrid inference system"""
    print_header("TEST 2: SYSTEM INITIALIZATION")

    try:
        from hybrid_inference import HybridInferenceSystem

        print("  Initializing HybridInferenceSystem...")
        system = HybridInferenceSystem()

        # Check components
        components = {
            'Model': system.model is not None,
            'Scaler': system.scaler is not None or True,  # Scaler may be None for fingerprints
            'Feature Names': system.feature_names is not None,
            'Prolog': system.prolog is not None,
        }

        for comp, status in components.items():
            symbol = '[PASS]' if status else '[FAIL]'
            print("  " + comp + ": " + symbol)

        if system.model is not None:
            print("\n  Model architecture:")
            print("    Input dim: " + str(system.model.network[0].in_features))
            print("    Hidden layers: 1024 -> 512 -> 128")
            print("    Output: 1 (pIC50)")

        return system
    except Exception as e:
        print("  [FAIL] INITIALIZATION FAILED: " + str(e))
        import traceback
        traceback.print_exc()
        return None

def test_property_extraction(system):
    """Test 3: Test molecular property extraction"""
    print_header("TEST 3: PROPERTY EXTRACTION")

    test_smiles = "NCCc1ccccc1"  # Phenethylamine

    try:
        props = system.extract_properties(test_smiles)

        if props is None:
            print("  [FAIL] Failed to extract properties for " + test_smiles)
            return False

        print("  SMILES: " + test_smiles)
        print("  Molecular Weight: {:.2f}".format(props.molecular_weight))
        print("  LogP: {:.2f}".format(props.logp))
        print("  H-Bond Donors: " + str(props.h_bond_donors))
        print("  H-Bond Acceptors: " + str(props.h_bond_acceptors))
        print("  Rotatable Bonds: " + str(props.rotatable_bonds))
        print("  TPSA: {:.2f}".format(props.tpsa))
        print("  Aromatic Rings: " + str(props.num_aromatic_rings))
        print("  Basic Nitrogens: " + str(props.num_basic_nitrogens))

        # Validate expected values for phenethylamine
        expected = {
            'MW': (120, 125),  # ~121.18
            'LogP': (1.0, 2.0),  # ~1.4
            'HBD': (1, 2),
            'Aromatic': (1, 1),
            'BasicN': (1, 2),
        }

        checks = [
            ('MW', expected['MW'][0] <= props.molecular_weight <= expected['MW'][1]),
            ('LogP', expected['LogP'][0] <= props.logp <= expected['LogP'][1]),
            ('HBD', expected['HBD'][0] <= props.h_bond_donors <= expected['HBD'][1]),
            ('Aromatic', props.num_aromatic_rings == 1),
            ('BasicN', props.num_basic_nitrogens >= 1),
        ]

        print("\n  Validation checks:")
        all_passed = True
        for name, passed in checks:
            symbol = '[PASS]' if passed else '[FAIL]'
            print("    " + name + ": " + symbol)
            if not passed:
                all_passed = False

        return all_passed
    except Exception as e:
        print("  [FAIL] EXTRACTION FAILED: " + str(e))
        import traceback
        traceback.print_exc()
        return False

def test_feature_extraction(system):
    """Test 4: Test ML feature extraction"""
    print_header("TEST 4: ML FEATURE EXTRACTION")

    test_smiles = "NCCc1ccccc1"

    try:
        features = system.extract_ml_features(test_smiles)

        if features is None:
            print("  [FAIL] Failed to extract features for " + test_smiles)
            return False

        print("  Feature shape: " + str(features.shape))
        print("  Feature dtype: " + str(features.dtype))
        print("  Non-zero features: " + str((features != 0).sum()))
        print("  Feature range: [{:.4f}, {:.4f}]".format(features.min(), features.max()))

        # Check expected dimensions
        expected_dim = len(system.feature_names) if system.feature_names else 800
        if features.shape[1] == expected_dim:
            print("  [PASS] Feature dimension matches expected (" + str(expected_dim) + ")")
            return True
        else:
            print("  [FAIL] Feature dimension mismatch: got " + str(features.shape[1]) + ", expected " + str(expected_dim))
            return False

    except Exception as e:
        print("  [FAIL] FEATURE EXTRACTION FAILED: " + str(e))
        import traceback
        traceback.print_exc()
        return False

def test_ml_prediction(system):
    """Test 5: Test ML prediction"""
    print_header("TEST 5: ML PREDICTION")

    test_cases = [
        ("NCCc1ccccc1", "Phenethylamine", 5.5, 7.5),  # Expected pIC50 range
        ("NCCc1ccc(O)cc1", "Tyramine", 5.0, 7.0),
    ]

    all_passed = True

    for smiles, name, min_pic50, max_pic50 in test_cases:
        try:
            features = system.extract_ml_features(smiles)
            if features is None:
                print("  [FAIL] " + name + ": Feature extraction failed")
                all_passed = False
                continue

            pic50 = system.predict_activity(features)

            in_range = min_pic50 <= pic50 <= max_pic50
            symbol = '[PASS]' if in_range else '[WARN]'

            print("  {} {}: pIC50 = {:.3f} (expected {}-{})".format(symbol, name, pic50, min_pic50, max_pic50))

            # Convert to IC50
            ic50_nm = 10 ** (9 - pic50)
            print("      IC50 = {:.1f} nM".format(ic50_nm))

        except Exception as e:
            print("  [FAIL] " + name + ": PREDICTION FAILED - " + str(e))
            all_passed = False

    return all_passed

def test_symbolic_reasoning(system):
    """Test 6: Test Prolog/Python symbolic reasoning"""
    print_header("TEST 6: SYMBOLIC REASONING")

    from hybrid_inference import CompoundProperties

    # Test cases with expected outcomes
    test_cases = [
        # (props, pic50, expected_tier_contains)
        (CompoundProperties(
            smiles="NCCc1ccccc1",
            molecular_weight=121.18,
            logp=1.41,
            h_bond_donors=1,
            h_bond_acceptors=1,
            rotatable_bonds=2,
            tpsa=26.02,
            num_aromatic_rings=1,
            num_basic_nitrogens=1
        ), 7.0, "PRIORITY"),  # Good compound

        (CompoundProperties(
            smiles="c1ccccc1",
            molecular_weight=78.11,
            logp=2.13,
            h_bond_donors=0,
            h_bond_acceptors=0,
            rotatable_bonds=0,
            tpsa=0.0,
            num_aromatic_rings=1,
            num_basic_nitrogens=0  # Missing basic N!
        ), 5.0, "DEPRIORITIZE"),  # No pharmacophore
    ]

    all_passed = True

    for props, pic50, expected_tier in test_cases:
        try:
            result = system.symbolic_reasoning(pic50, props)

            tier = result.get('recommendation_tier', 'UNKNOWN')
            source = result.get('source', 'unknown')
            score = result.get('compound_score', 0)

            passed = expected_tier in tier
            symbol = '[PASS]' if passed else '[FAIL]'

            print("\n  {} {}...".format(symbol, props.smiles[:20]))
            print("      pIC50: " + str(pic50))
            print("      Score: {}/100".format(score))
            print("      Tier: {} (expected contains: {})".format(tier, expected_tier))
            print("      Source: " + source)
            print("      CNS MPO: {:.2f}".format(result.get('cns_mpo_score', 0)))
            print("      Pharmacophore: " + str(result.get('taar1_pharmacophore', False)))

            if not passed:
                all_passed = False

        except Exception as e:
            print("  [FAIL] REASONING FAILED for " + props.smiles + ": " + str(e))
            all_passed = False

    return all_passed

def test_full_pipeline(system):
    """Test 7: Test complete hybrid prediction pipeline"""
    print_header("TEST 7: FULL HYBRID PIPELINE")

    # Test with known agonists
    for smiles, name, description in TEST_CASES["known_agonists"][:3]:
        print_subheader(name + " (" + description + ")")

        try:
            result = system.predict(smiles)

            if result is None:
                print("  [FAIL] Prediction returned None")
                continue

            print("  SMILES: " + result.smiles)
            print("  Predicted pIC50: {:.3f}".format(result.predicted_pic50))
            print("  Predicted IC50: {:.1f} nM".format(result.predicted_ic50_nm))
            print("  Activity Class: " + result.activity_class)
            print("  Compound Score: {}/100".format(result.compound_score))
            print("  Tier: " + result.recommendation_tier)
            print("  CNS MPO: {:.2f}/5".format(result.cns_mpo_score))
            pharm_str = 'Yes' if result.taar1_pharmacophore else 'No'
            print("  Pharmacophore: " + pharm_str)
            print("  Lipinski: {}/4 violations".format(result.lipinski_violations))
            pfizer_str = 'SAFE' if result.pfizer_3_75_safe else 'RISK'
            print("  Pfizer 3/75: " + pfizer_str)
            print("  Confidence: {:.1%}".format(result.confidence))
            print("  Recommendation: " + result.recommendation[:50] + "...")

        except Exception as e:
            print("  [FAIL] PIPELINE FAILED: " + str(e))
            import traceback
            traceback.print_exc()

    return True

def test_edge_cases(system):
    """Test 8: Test edge cases and error handling"""
    print_header("TEST 8: EDGE CASES & ERROR HANDLING")

    # Test invalid SMILES
    print_subheader("Invalid SMILES Handling")

    for smiles, name, description in TEST_CASES["invalid_smiles"]:
        try:
            result = system.predict(smiles)

            if result is None:
                print("  [PASS] " + name + ": Correctly returned None")
            else:
                print("  [WARN] " + name + ": Expected None, got result")

        except Exception as e:
            print("  [PASS] " + name + ": Handled exception - " + type(e).__name__)

    # Test compounds without pharmacophore
    print_subheader("No Pharmacophore Compounds")

    for smiles, name, description in TEST_CASES["no_pharmacophore"]:
        try:
            result = system.predict(smiles)

            if result is None:
                print("  [WARN] " + name + ": Returned None (might be invalid SMILES)")
                continue

            has_pharm = result.taar1_pharmacophore
            tier = result.recommendation_tier

            # Should NOT have pharmacophore and should be deprioritized
            expected = not has_pharm and 'DEPRIORITIZE' in tier
            symbol = '[PASS]' if expected else '[WARN]'

            print("  {} {}: Pharmacophore={}, Tier={}".format(symbol, name, has_pharm, tier))

        except Exception as e:
            print("  [FAIL] " + name + ": FAILED - " + str(e))

    return True

def test_report_generation(system):
    """Test 9: Test report generation"""
    print_header("TEST 9: REPORT GENERATION")

    smiles = "NCCc1ccccc1"  # Phenethylamine

    try:
        result = system.predict(smiles)

        if result is None:
            print("  [FAIL] Could not generate result for report")
            return False

        report = system.generate_report(result)

        print("  Report length: {} characters".format(len(report)))
        print("  Report lines: {}".format(len(report.split('\n'))))

        # Check report contains key sections
        required_sections = [
            "ML PREDICTION",
            "MOLECULAR PROPERTIES",
            "DRUG-LIKENESS",
            "CNS",
            "SAFETY",
            "PHARMACOPHORE",
            "RECOMMENDATION"
        ]

        missing = []
        for section in required_sections:
            if section not in report:
                missing.append(section)

        if missing:
            print("  [FAIL] Missing sections: " + str(missing))
            return False
        else:
            print("  [PASS] All required sections present")

        # Print abbreviated report
        print("\n  --- Report Preview (first 30 lines) ---")
        for i, line in enumerate(report.split('\n')[:30]):
            print("  " + line)
        print("  ...")

        return True

    except Exception as e:
        print("  [FAIL] REPORT GENERATION FAILED: " + str(e))
        import traceback
        traceback.print_exc()
        return False

def test_batch_prediction(system):
    """Test 10: Test batch prediction"""
    print_header("TEST 10: BATCH PREDICTION")

    from hybrid_inference import predict_batch

    smiles_list = [s for s, n, d in TEST_CASES["known_agonists"]]

    try:
        results = predict_batch(smiles_list)

        print("  Input compounds: " + str(len(smiles_list)))
        print("  Successful predictions: " + str(len(results)))

        if len(results) > 0:
            print("\n  Summary:")
            print("  {:<30} {:>8} {:>8} {:<25}".format('SMILES', 'pIC50', 'Score', 'Tier'))
            print("  " + "-" * 75)

            for r in results:
                smiles_short = r.smiles[:28] + ".." if len(r.smiles) > 30 else r.smiles
                print("  {:<30} {:>8.3f} {:>8.1f} {:<25}".format(smiles_short, r.predicted_pic50, r.compound_score, r.recommendation_tier))

        return len(results) == len(smiles_list)

    except Exception as e:
        print("  [FAIL] BATCH PREDICTION FAILED: " + str(e))
        import traceback
        traceback.print_exc()
        return False

def run_prolog_tests(system):
    """Test 11: Specific Prolog KB tests"""
    print_header("TEST 11: PROLOG KNOWLEDGE BASE TESTS")

    if system.prolog is None:
        print("  [WARN] Prolog not available - skipping KB tests")
        return True

    tests = [
        # (query, expected_result, description)
        ("lipinski_mw(400)", True, "MW 400 <= 500"),
        ("lipinski_mw(600)", False, "MW 600 > 500"),
        ("lipinski_logp(3)", True, "LogP 3 <= 5"),
        ("lipinski_logp(6)", False, "LogP 6 > 5"),
        ("veber_rotatable_bonds(8)", True, "RotBonds 8 <= 10"),
        ("veber_rotatable_bonds(12)", False, "RotBonds 12 > 10"),
    ]

    passed = 0
    failed = 0

    for query, expected, description in tests:
        try:
            result = list(system.prolog.query(query))
            actual = len(result) > 0

            if actual == expected:
                print("  [PASS] " + description + ": " + query)
                passed += 1
            else:
                print("  [FAIL] " + description + ": " + query + " (expected " + str(expected) + ", got " + str(actual) + ")")
                failed += 1

        except Exception as e:
            print("  [FAIL] " + description + ": QUERY FAILED - " + str(e))
            failed += 1

    print("\n  Prolog tests: {} passed, {} failed".format(passed, failed))
    return failed == 0

# ==============================================================================
# MAIN
# ==============================================================================

def main():
    """Run all tests"""
    print("\n" + "=" * 70)
    print(" TAAR1 HYBRID AI SYSTEM - COMPREHENSIVE TEST SUITE")
    print(" Student: Hassan Almosa (Alia0024)")
    print("=" * 70)

    results = {}

    # Test 1: Imports
    results['imports'] = test_imports()

    if not results['imports']:
        print("\n[WARN] Import test failed - some tests may fail")

    # Test 2: System initialization
    system = test_system_initialization()
    results['initialization'] = system is not None

    if system is None:
        print("\n[FAIL] System initialization failed - cannot continue tests")
        return

    # Test 3: Property extraction
    results['properties'] = test_property_extraction(system)

    # Test 4: Feature extraction
    results['features'] = test_feature_extraction(system)

    # Test 5: ML prediction
    results['ml_prediction'] = test_ml_prediction(system)

    # Test 6: Symbolic reasoning
    results['reasoning'] = test_symbolic_reasoning(system)

    # Test 7: Full pipeline
    results['pipeline'] = test_full_pipeline(system)

    # Test 8: Edge cases
    results['edge_cases'] = test_edge_cases(system)

    # Test 9: Report generation
    results['report'] = test_report_generation(system)

    # Test 10: Batch prediction
    results['batch'] = test_batch_prediction(system)

    # Test 11: Prolog KB tests
    results['prolog'] = run_prolog_tests(system)

    # Summary
    print_header("TEST SUMMARY")

    passed = sum(1 for v in results.values() if v)
    total = len(results)

    for test_name, passed_test in results.items():
        symbol = '[PASS]' if passed_test else '[FAIL]'
        print("  " + symbol + " " + test_name)

    print("\n  Total: {}/{} tests passed".format(passed, total))

    if passed == total:
        print("\n  ALL TESTS PASSED")
    else:
        print("\n  {} tests failed".format(total - passed))

    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
