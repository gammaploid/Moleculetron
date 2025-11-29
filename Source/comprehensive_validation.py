# ==============================================================================
# Student Name: Hassan Almosa
# Student FAN: Alia0024
# File: comprehensive_validation.py
# Date: 21-11-2025
# Description: Hybrid AI inference system combining MLP deep learning with
#Tests the TAAR1 Hybrid AI System on 20 compounds:
#- Known TAAR1 agonists
#- Known inactives (no pharmacophore)
#- Edge cases (related targets)
#Generates data for report Section 5 (Evaluation and Analysis)
"""
#!/usr/bin/env python3
"""

import sys
from pathlib import Path
import json
from dataclasses import asdict

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent))

from hybrid_inference import HybridInferenceSystem, HybridResult

# Test compound sets
TEST_COMPOUNDS = {
    # =====================
    # KNOWN TAAR1 AGONISTS
    # =====================
    "known_agonists": [
        {"smiles": "NCCc1ccccc1", "name": "Phenethylamine", "notes": "Primary endogenous TAAR1 agonist"},
        {"smiles": "NCCc1ccc(O)cc1", "name": "Tyramine", "notes": "Endogenous, food-derived"},
        {"smiles": "NCCc1ccc(O)c(O)c1", "name": "Dopamine", "notes": "Catecholamine, TAAR1 agonist"},
        {"smiles": "NCCc1c[nH]c2ccccc12", "name": "Tryptamine", "notes": "Indoleamine, endogenous"},
        {"smiles": "CC(N)Cc1ccccc1", "name": "Amphetamine", "notes": "Synthetic TAAR1 agonist"},
        {"smiles": "NCC(O)c1ccc(O)cc1", "name": "Octopamine", "notes": "Invertebrate neurotransmitter"},
        {"smiles": "NCCc1ccc(O)c(OC)c1", "name": "3-Methoxytyramine", "notes": "Dopamine metabolite"},
    ],

    # =====================
    # KNOWN INACTIVES
    # =====================
    "known_inactives": [
        {"smiles": "c1ccccc1", "name": "Benzene", "notes": "No basic nitrogen"},
        {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "name": "Aspirin", "notes": "No basic nitrogen"},
        {"smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "name": "Ibuprofen", "notes": "No basic nitrogen"},
        {"smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "name": "Caffeine", "notes": "No basic nitrogen"},
        {"smiles": "Nc1ccc(S(=O)(=O)Nc2ccccn2)cc1", "name": "Sulfapyridine", "notes": "Sulfonamide, wrong N type"},
        {"smiles": "CC(=O)Nc1ccc(O)cc1", "name": "Paracetamol", "notes": "Amide N, not basic"},
    ],

    # =====================
    # EDGE CASES
    # =====================
    "edge_cases": [
        {"smiles": "NCCc1c[nH]c2ccc(O)cc12", "name": "Serotonin", "notes": "Related target (5-HT receptor)"},
        {"smiles": "NCCc1cnc[nH]1", "name": "Histamine", "notes": "Related biogenic amine"},
        {"smiles": "CC(N)Cc1ccc2OCOc2c1", "name": "MDMA", "notes": "Amphetamine derivative"},
        {"smiles": "CNC(C)Cc1ccccc1", "name": "Methamphetamine", "notes": "Secondary amine"},
        {"smiles": "NCCc1ccc(Cl)cc1", "name": "4-Chlorophenethylamine", "notes": "Halogenated PEA analog"},
        {"smiles": "NCCC1=CNC2=CC=CC=C12", "name": "Tryptamine (alt)", "notes": "Alternate SMILES"},
        {"smiles": "CC(N)Cc1ccc(O)c(O)c1", "name": "Alpha-methyldopamine", "notes": "Dopamine analog"},
    ],
}


def run_comprehensive_validation():
    """Run validation on all test compounds"""

    print("=" * 70)
    print("TAAR1 HYBRID AI SYSTEM - COMPREHENSIVE VALIDATION")
    print("=" * 70)
    print()

    # Initialize system
    print("Initializing Hybrid Inference System...")
    try:
        system = HybridInferenceSystem()
        print("System initialized successfully!")
        print()
    except Exception as e:
        print(f"ERROR: Failed to initialize system: {e}")
        return None

    # Store results
    all_results = {}
    statistics = {
        "total": 0,
        "successful": 0,
        "failed": 0,
        "by_tier": {},
        "pharmacophore_present": 0,
        "pharmacophore_absent": 0,
        "ml_modified_by_prolog": 0,
    }

    # Process each category
    for category, compounds in TEST_COMPOUNDS.items():
        print("-" * 70)
        print(f"CATEGORY: {category.upper().replace('_', ' ')}")
        print("-" * 70)

        category_results = []

        for compound in compounds:
            smiles = compound["smiles"]
            name = compound["name"]
            notes = compound["notes"]

            print(f"\nTesting: {name}")
            print(f"  SMILES: {smiles}")

            try:
                result = system.predict(smiles)

                if result:
                    statistics["successful"] += 1

                    # Track tier distribution
                    tier = result.recommendation_tier
                    statistics["by_tier"][tier] = statistics["by_tier"].get(tier, 0) + 1

                    # Track pharmacophore
                    if result.taar1_pharmacophore:
                        statistics["pharmacophore_present"] += 1
                    else:
                        statistics["pharmacophore_absent"] += 1

                    # Check if Prolog modified the outcome
                    # (High ML activity but deprioritized due to rules)
                    if result.predicted_pic50 >= 6.0 and "DEPRIORITIZE" in tier:
                        statistics["ml_modified_by_prolog"] += 1

                    # Print summary
                    print(f"  pIC50: {result.predicted_pic50:.2f} | IC50: {result.predicted_ic50_nm:.1f} nM")
                    print(f"  Activity: {result.activity_class} | TAAR1: {result.taar1_activity_class}")
                    print(f"  Pharmacophore: {'YES' if result.taar1_pharmacophore else 'NO'}")
                    print(f"  Lipinski: {result.lipinski_violations}/4 | Veber: {'PASS' if result.veber_compliant else 'FAIL'}")
                    print(f"  CNS MPO: {result.cns_mpo_score:.1f}/5")
                    print(f"  Score: {result.compound_score:.0f}/100 | TIER: {tier}")
                    print(f"  >>> {result.recommendation}")

                    category_results.append({
                        "name": name,
                        "smiles": smiles,
                        "notes": notes,
                        "pic50": result.predicted_pic50,
                        "ic50_nm": result.predicted_ic50_nm,
                        "activity_class": result.activity_class,
                        "taar1_class": result.taar1_activity_class,
                        "pharmacophore": result.taar1_pharmacophore,
                        "lipinski_violations": result.lipinski_violations,
                        "veber_compliant": result.veber_compliant,
                        "cns_mpo": result.cns_mpo_score,
                        "score": result.compound_score,
                        "tier": tier,
                        "recommendation": result.recommendation,
                        "confidence": result.confidence,
                    })
                else:
                    statistics["failed"] += 1
                    print(f"  ERROR: Failed to process compound")
                    category_results.append({
                        "name": name,
                        "smiles": smiles,
                        "notes": notes,
                        "error": "Processing failed"
                    })

            except Exception as e:
                statistics["failed"] += 1
                print(f"  ERROR: {e}")
                category_results.append({
                    "name": name,
                    "smiles": smiles,
                    "notes": notes,
                    "error": str(e)
                })

            statistics["total"] += 1

        all_results[category] = category_results

    # Print summary statistics
    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)
    print(f"\nTotal compounds tested: {statistics['total']}")
    print(f"Successfully processed: {statistics['successful']}")
    print(f"Failed to process: {statistics['failed']}")
    print(f"\nPharmacophore present: {statistics['pharmacophore_present']}")
    print(f"Pharmacophore absent: {statistics['pharmacophore_absent']}")
    print(f"\nML predictions modified by Prolog: {statistics['ml_modified_by_prolog']}")

    print("\n" + "-" * 40)
    print("DISTRIBUTION BY RECOMMENDATION TIER:")
    print("-" * 40)
    for tier, count in sorted(statistics["by_tier"].items()):
        pct = (count / statistics["successful"]) * 100 if statistics["successful"] > 0 else 0
        print(f"  {tier}: {count} ({pct:.1f}%)")

    # Calculate key metrics
    print("\n" + "-" * 40)
    print("KEY HYBRID SYSTEM METRICS:")
    print("-" * 40)

    # Known agonists that were correctly recommended
    agonist_results = all_results.get("known_agonists", [])
    correct_agonists = sum(1 for r in agonist_results if r.get("tier") in ["PRIORITY_CANDIDATE", "HIGH_PRIORITY", "INVESTIGATE"])
    print(f"Known agonists correctly recommended: {correct_agonists}/{len(agonist_results)}")

    # Known inactives that were correctly deprioritized
    inactive_results = all_results.get("known_inactives", [])
    correct_inactives = sum(1 for r in inactive_results if "DEPRIORITIZE" in r.get("tier", "") or r.get("tier") == "REJECT")
    print(f"Known inactives correctly deprioritized: {correct_inactives}/{len(inactive_results)}")

    # Symbolic layer impact
    total_processed = statistics["successful"]
    pharm_filtered = statistics["pharmacophore_absent"]
    if total_processed > 0:
        filter_rate = (pharm_filtered / total_processed) * 100
        print(f"\nSymbolic layer filtered (no pharmacophore): {pharm_filtered}/{total_processed} ({filter_rate:.1f}%)")

    # Save results to JSON
    output_file = Path(__file__).parent.parent / "Results" / "comprehensive_validation_results.json"
    output_file.parent.mkdir(exist_ok=True)

    output_data = {
        "statistics": statistics,
        "results": all_results,
        "analysis": {
            "correct_agonist_rate": correct_agonists / len(agonist_results) if agonist_results else 0,
            "correct_inactive_rate": correct_inactives / len(inactive_results) if inactive_results else 0,
            "symbolic_filter_rate": pharm_filtered / total_processed if total_processed > 0 else 0,
        }
    }

    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\n\nResults saved to: {output_file}")

    return output_data


if __name__ == "__main__":
    results = run_comprehensive_validation()
