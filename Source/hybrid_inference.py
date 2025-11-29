# ==============================================================================
# Student Name: Hassan Almosa
# Student FAN: Alia0024
# File: hybrid_inference.py
# Date: 21-11-2025
# Description: Hybrid AI inference system combining MLP deep learning with
#              Prolog symbolic reasoning for TAAR1 drug discovery.
# ==============================================================================
# TAAR1 QSAR Hybrid AI Inference System
# ==============================================================================
# Combines MLP deep learning predictions with Prolog symbolic reasoning
# for drug discovery compound assessment
# ==============================================================================

import os
import pickle
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
import numpy as np

# PyTorch
import torch
import torch.nn as nn

# RDKit for molecular properties
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, AllChem, Lipinski
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("Warning: RDKit not available. Feature extraction will fail.")

# Prolog integration
try:
    from pyswip import Prolog
    PROLOG_AVAILABLE = True
except ImportError:
    PROLOG_AVAILABLE = False
    print("Warning: PySwip not available. Using Python fallback for reasoning.")

# ==============================================================================
# PATHS
# ==============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
PROLOG_KB = PROJECT_ROOT / "Prolog" / "drug_discovery_rules.pl"
MODELS_DIR = PROJECT_ROOT / "Models"
ARTIFACTS_DIR = MODELS_DIR / "feature_artifacts"

# ==============================================================================
# MLP MODEL DEFINITION (matches training architecture)
# ==============================================================================

class MLP(nn.Module):
    """MLP model matching the trained architecture from notebook 12"""

    def __init__(self, input_dim: int, hidden_dims: List[int] = [1024, 512, 128], dropout: float = 0.4):
        super(MLP, self).__init__()

        layers = []

        # First layer
        layers.append(nn.Linear(input_dim, hidden_dims[0]))
        layers.append(nn.BatchNorm1d(hidden_dims[0]))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))

        # Hidden layers
        for i in range(len(hidden_dims) - 1):
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i+1]))
            layers.append(nn.BatchNorm1d(hidden_dims[i+1]))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

        # Output layer
        layers.append(nn.Linear(hidden_dims[-1], 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(-1)

# ==============================================================================
# DATA STRUCTURES
# ==============================================================================

@dataclass
class CompoundProperties:
    """Molecular properties for Prolog reasoning"""
    smiles: str
    molecular_weight: float
    logp: float
    h_bond_donors: int
    h_bond_acceptors: int
    rotatable_bonds: int
    tpsa: float
    num_aromatic_rings: int
    num_basic_nitrogens: int

@dataclass
class ExplanationResult:
    """Natural language explanations for compound assessment (Phase 1.5)"""
    activity: str
    comparison: str
    lipinski: str
    veber: str
    cns_mpo: str
    pharmacophore: str
    safety: str
    tier: str

@dataclass
class HybridResult:
    """Complete hybrid inference result (ENHANCED Phase 1.1 + 1.2 + 1.3 + 1.5)"""
    smiles: str
    predicted_pic50: float
    predicted_ic50_nm: float
    activity_class: str
    taar1_activity_class: str
    development_stage: str
    # Phase 1.3: Tiered recommendation system
    compound_score: float      # 0-100 overall score
    recommendation_tier: str   # PRIORITY_CANDIDATE, HIGH_PRIORITY, INVESTIGATE, OPTIMIZE, DEPRIORITIZE, REJECT
    lipinski_violations: int
    lipinski_details: List[str]
    veber_violations: int
    veber_compliant: bool
    cns_mpo_score: float
    cns_mpo_class: str
    lead_like: bool
    lead_violations: int
    pfizer_3_75_safe: bool
    gsk_4_400_compliant: bool
    ligand_efficiency: float
    bei: float
    lle: float
    tpsa_category: str
    bbb_permeable: bool
    taar1_pharmacophore: bool
    more_potent_than_endogenous: bool
    recommendation: str
    confidence: float
    reasons: str
    properties: Dict[str, Any]
    # Phase 1.5: Explanation system
    explanations: Optional[Dict[str, str]] = None

# ==============================================================================
# HYBRID INFERENCE SYSTEM
# ==============================================================================

class HybridInferenceSystem:
    """
    Hybrid AI system combining MLP predictions with Prolog symbolic reasoning
    for TAAR1 drug candidate assessment.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        scaler_path: Optional[str] = None,
        feature_names_path: Optional[str] = None,
        prolog_kb_path: Optional[str] = None
    ):
        """
        Initialize the hybrid inference system.

        Args:
            model_path: Path to MLP model checkpoint (.pt file)
            scaler_path: Path to fitted scaler (.pkl file)
            feature_names_path: Path to feature names list (.pkl file)
            prolog_kb_path: Path to Prolog knowledge base (.pl file)
        """
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.prolog = None
        # Device selection: CUDA > MPS > CPU
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = torch.device('mps')
        else:
            self.device = torch.device('cpu')

        # Set default paths
        if model_path is None:
            model_path = MODELS_DIR / "mlp_best.pt"
        elif Path(model_path).is_dir():
            # If directory given, look for mlp_best.pt inside
            model_path = Path(model_path) / "mlp_best.pt"
        if prolog_kb_path is None:
            prolog_kb_path = PROLOG_KB

        # Load components
        self._load_model(str(model_path))
        self._load_scaler(scaler_path)
        self._load_feature_names(feature_names_path)
        self._load_prolog(prolog_kb_path)

    def _load_model(self, model_path):
        """Load trained MLP model"""
        try:
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

            # Infer input dimension from model state
            first_layer_weight = checkpoint['model_state_dict']['network.0.weight']
            input_dim = first_layer_weight.shape[1]

            self.model = MLP(input_dim=input_dim, hidden_dims=[1024, 512, 128], dropout=0.4)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            print(f"MLP model loaded: input_dim={input_dim}")
        except Exception as e:
            print(f"Error loading model: {e}")

    def _load_scaler(self, scaler_path):
        """Load fitted StandardScaler"""
        if scaler_path is None:
            # Find latest PRUNED scaler (matches model features)
            scaler_files = sorted(ARTIFACTS_DIR.glob("pruned_scaler_*.pkl"))
            if scaler_files:
                scaler_path = scaler_files[-1]

        if scaler_path and Path(scaler_path).exists():
            try:
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                print(f"Scaler loaded from {scaler_path}")
            except Exception as e:
                # Fingerprint features are often used without scaling
                # or the scaler file may be in a different format
                print(f"Scaler not loaded (fingerprints may not need scaling): {e}")
                self.scaler = None

    def _load_feature_names(self, feature_names_path):
        """Load feature names for proper ordering"""
        if feature_names_path is None:
            # Find latest PRUNED feature names (800 features, matches model)
            feature_files = sorted(ARTIFACTS_DIR.glob("pruned_features_*.pkl"))
            if feature_files:
                feature_names_path = feature_files[-1]

        if feature_names_path and Path(feature_names_path).exists():
            try:
                with open(feature_names_path, 'rb') as f:
                    self.feature_names = pickle.load(f)
                print(f"Feature names loaded: {len(self.feature_names)} features")
            except Exception as e:
                print(f"Error loading feature names: {e}")

    def _load_prolog(self, kb_path):
        """Load Prolog knowledge base"""
        if PROLOG_AVAILABLE and Path(kb_path).exists():
            try:
                self.prolog = Prolog()
                self.prolog.consult(str(kb_path))
                print(f"Prolog KB loaded from {kb_path}")
            except Exception as e:
                print(f"Error loading Prolog KB: {e}")
                self.prolog = None
        else:
            print("Using Python fallback for symbolic reasoning")

    def extract_properties(self, smiles: str) -> Optional[CompoundProperties]:
        """Extract molecular properties from SMILES for Prolog reasoning"""
        if not RDKIT_AVAILABLE:
            return None

        # Validate input
        if not smiles or not isinstance(smiles, str) or len(smiles.strip()) == 0:
            return None

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # Count basic nitrogens (protonatable at physiological pH)
        basic_n_count = 0
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 7:  # Nitrogen
                # Check if basic (primary, secondary, tertiary amine, not amide/nitro)
                if atom.GetTotalNumHs() > 0 or atom.GetFormalCharge() > 0:
                    # Check not part of amide, nitro, or aromatic
                    is_basic = True
                    for neighbor in atom.GetNeighbors():
                        if neighbor.GetAtomicNum() == 6:  # Carbon neighbor
                            # Check for carbonyl (amide)
                            for n2 in neighbor.GetNeighbors():
                                if n2.GetAtomicNum() == 8 and neighbor.GetBondBetweenAtoms(neighbor.GetIdx(), n2.GetIdx()):
                                    bond = mol.GetBondBetweenAtoms(neighbor.GetIdx(), n2.GetIdx())
                                    if bond and bond.GetBondTypeAsDouble() == 2:
                                        is_basic = False
                    if is_basic and not atom.GetIsAromatic():
                        basic_n_count += 1

        return CompoundProperties(
            smiles=smiles,
            molecular_weight=Descriptors.MolWt(mol),
            logp=Descriptors.MolLogP(mol),
            h_bond_donors=Lipinski.NumHDonors(mol),
            h_bond_acceptors=Lipinski.NumHAcceptors(mol),
            rotatable_bonds=Lipinski.NumRotatableBonds(mol),
            tpsa=Descriptors.TPSA(mol),
            num_aromatic_rings=Descriptors.NumAromaticRings(mol),
            num_basic_nitrogens=basic_n_count  # Actual count (0 if no basic N)
        )

    def extract_ml_features(self, smiles: str) -> Optional[np.ndarray]:
        """Extract fingerprint features for MLP prediction"""
        if not RDKIT_AVAILABLE or self.feature_names is None:
            return None

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # Generate Morgan fingerprint (2048 bits, radius 2)
        morgan_fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
        morgan_array = np.array(morgan_fp)

        # Generate MACCS keys (167 bits)
        from rdkit.Chem import MACCSkeys
        maccs_fp = MACCSkeys.GenMACCSKeys(mol)
        maccs_array = np.array(maccs_fp)

        # Create feature dictionary with proper names
        features = {}
        for i in range(2048):
            features[f'Morgan_{i}'] = morgan_array[i]
        for i in range(167):
            features[f'MACCS_{i}'] = maccs_array[i]

        # Also add RDKit descriptors in case they're in the feature set
        for name, func in Descriptors.descList:
            try:
                features[name] = func(mol)
            except:
                features[name] = 0

        # Extract features in correct order (matching training)
        feature_vector = []
        for fname in self.feature_names:
            if fname in features:
                val = features[fname]
                if isinstance(val, (int, float)):
                    feature_vector.append(0 if np.isnan(val) else val)
                else:
                    feature_vector.append(int(val))
            else:
                feature_vector.append(0)

        return np.array(feature_vector, dtype=np.float32).reshape(1, -1)

    def predict_activity(self, features: np.ndarray) -> float:
        """Make MLP prediction for pIC50"""
        if self.model is None:
            raise ValueError("Model not loaded")

        # Scale features
        if self.scaler is not None:
            features_scaled = self.scaler.transform(features)
        else:
            features_scaled = features

        # Predict
        with torch.no_grad():
            x = torch.tensor(features_scaled, dtype=torch.float32)
            pred = self.model(x).item()

        return pred

    def symbolic_reasoning(self, pic50: float, props: CompoundProperties) -> Dict[str, Any]:
        """Apply Prolog symbolic reasoning or Python fallback"""
        if self.prolog is not None:
            return self._prolog_reasoning(pic50, props)
        else:
            return self._python_reasoning(pic50, props)

    def generate_explanations(self, pic50: float, props: CompoundProperties, tier: str) -> Dict[str, str]:
        """Generate natural language explanations (Phase 1.5).

        Uses Prolog explanation predicates if available, otherwise Python fallback.
        """
        explanations = {}

        if self.prolog is not None:
            try:
                # Activity explanation
                act_query = f"get_activity_explanation({pic50}, Exp)"
                act_result = list(self.prolog.query(act_query))
                explanations['activity'] = str(act_result[0]['Exp']) if act_result else ''

                # Comparison explanation
                comp_query = f"get_comparison_explanation({pic50}, Exp)"
                comp_result = list(self.prolog.query(comp_query))
                explanations['comparison'] = str(comp_result[0]['Exp']) if comp_result else ''

                # Lipinski explanation
                lip_query = f"get_lipinski_explanation({props.molecular_weight}, {props.logp}, {props.h_bond_donors}, {props.h_bond_acceptors}, Exp)"
                lip_result = list(self.prolog.query(lip_query))
                explanations['lipinski'] = str(lip_result[0]['Exp']) if lip_result else ''

                # Veber explanation
                veber_query = f"get_veber_explanation({props.tpsa}, {props.rotatable_bonds}, {props.h_bond_donors}, {props.h_bond_acceptors}, Exp)"
                veber_result = list(self.prolog.query(veber_query))
                explanations['veber'] = str(veber_result[0]['Exp']) if veber_result else ''

                # CNS explanation
                cns_query = f"get_cns_explanation({props.molecular_weight}, {props.logp}, {props.tpsa}, {props.h_bond_donors}, Exp)"
                cns_result = list(self.prolog.query(cns_query))
                explanations['cns_mpo'] = str(cns_result[0]['Exp']) if cns_result else ''

                # Pharmacophore explanation
                pharm_query = f"get_pharmacophore_explanation({props.num_basic_nitrogens}, {props.num_aromatic_rings}, Exp)"
                pharm_result = list(self.prolog.query(pharm_query))
                explanations['pharmacophore'] = str(pharm_result[0]['Exp']) if pharm_result else ''

                # Safety explanation
                safety_query = f"get_safety_explanation({props.logp}, {props.tpsa}, {props.molecular_weight}, Exp)"
                safety_result = list(self.prolog.query(safety_query))
                explanations['safety'] = str(safety_result[0]['Exp']) if safety_result else ''

                # Tier explanation
                tier_query = f"get_tier_explanation('{tier}', Exp)"
                tier_result = list(self.prolog.query(tier_query))
                explanations['tier'] = str(tier_result[0]['Exp']) if tier_result else ''

                explanations['source'] = 'prolog'
                return explanations

            except Exception as e:
                print(f"Prolog explanation error: {e}")

        # Python fallback for explanations
        return self._python_explanations(pic50, props, tier)

    def _python_explanations(self, pic50: float, props: CompoundProperties, tier: str) -> Dict[str, str]:
        """Python fallback for explanation generation."""

        # Activity explanation
        if pic50 >= 8.0:
            activity = 'The compound shows EXCEPTIONAL predicted activity (pIC50 >= 8.0), indicating sub-nanomolar potency.'
        elif pic50 >= 7.0:
            activity = 'The compound shows HIGH predicted activity (pIC50 7.0-8.0), indicating nanomolar potency.'
        elif pic50 >= 6.0:
            activity = 'The compound shows MODERATE predicted activity (pIC50 6.0-7.0), similar to endogenous trace amines.'
        elif pic50 >= 5.0:
            activity = 'The compound shows WEAK predicted activity (pIC50 5.0-6.0). Therapeutic relevance is limited.'
        else:
            activity = 'The compound shows POOR predicted activity (pIC50 < 5.0). Unlikely to have significant TAAR1 modulation.'

        # Comparison explanation
        if pic50 > 7.5:
            comparison = 'Predicted to be MORE POTENT than endogenous trace amines (phenethylamine, tyramine).'
        elif pic50 > 6.5:
            comparison = 'Predicted to have SIMILAR potency to endogenous trace amines.'
        else:
            comparison = 'Predicted to be LESS POTENT than endogenous trace amines.'

        # Lipinski explanation
        violations = sum([
            props.molecular_weight > 500,
            props.logp > 5,
            props.h_bond_donors > 5,
            props.h_bond_acceptors > 10
        ])
        if violations == 0:
            lipinski = 'FULLY COMPLIES with Lipinski\'s Rule of Five, predicting good oral bioavailability.'
        elif violations == 1:
            lipinski = 'Has ONE Lipinski violation, which is generally acceptable for drug development.'
        else:
            lipinski = f'Has {violations} Lipinski violations, suggesting potential oral bioavailability issues.'

        # Veber explanation
        veber_viol = (props.rotatable_bonds > 10) + (props.tpsa > 140 and (props.h_bond_donors + props.h_bond_acceptors) > 12)
        if veber_viol == 0:
            veber = 'PASSES Veber rules: good membrane permeability and oral absorption predicted.'
        else:
            veber = 'FAILS Veber rules, suggesting potential absorption issues.'

        # CNS MPO explanation
        cns_score = self._calculate_cns_mpo(props)
        if cns_score >= 4.0:
            cns_mpo = 'EXCELLENT CNS MPO score - optimal properties for blood-brain barrier penetration.'
        elif cns_score >= 3.0:
            cns_mpo = 'GOOD CNS MPO score - reasonable CNS penetration expected.'
        elif cns_score >= 2.0:
            cns_mpo = 'MODERATE CNS MPO score - CNS penetration may be limited.'
        else:
            cns_mpo = 'POOR CNS MPO score - significant barriers to CNS penetration predicted.'

        # Pharmacophore explanation
        if props.num_basic_nitrogens >= 1 and props.num_aromatic_rings >= 1:
            pharmacophore = 'Contains the ESSENTIAL TAAR1 PHARMACOPHORE: basic nitrogen + aromatic ring system.'
        elif props.num_basic_nitrogens >= 1:
            pharmacophore = 'Has basic nitrogen but LACKS aromatic ring system - reduced TAAR1 affinity expected.'
        elif props.num_aromatic_rings >= 1:
            pharmacophore = 'LACKS basic nitrogen - CRITICAL for TAAR1 binding.'
        else:
            pharmacophore = 'LACKS BOTH pharmacophore elements - unlikely to be a TAAR1 ligand.'

        # Safety explanation
        safety_parts = []
        if props.logp > 3 and props.tpsa < 75:
            safety_parts.append('CAUTION: Pfizer 3/75 rule flagged (toxicity risk).')
        else:
            safety_parts.append('Pfizer 3/75 safety rule PASSED.')
        if props.logp > 4 or props.molecular_weight > 400:
            safety_parts.append('GSK 4/400 rule flagged.')
        else:
            safety_parts.append('GSK 4/400 acceptable.')
        safety = ' '.join(safety_parts)

        # Tier explanation
        tier_explanations = {
            'PRIORITY_CANDIDATE': 'PRIORITY CANDIDATE: An EXCEPTIONAL drug candidate with high activity and excellent properties.',
            'HIGH_PRIORITY': 'HIGH PRIORITY: A STRONG candidate suitable for further development.',
            'INVESTIGATE': 'INVESTIGATE: A PROMISING compound warranting further study.',
            'OPTIMIZE': 'OPTIMIZE: Has POTENTIAL but requires significant optimization.',
            'DEPRIORITIZE_INACTIVE': 'DEPRIORITIZE: Predicted activity too low for therapeutic relevance.',
            'DEPRIORITIZE_NO_PHARMACOPHORE': 'DEPRIORITIZE: Lacks essential TAAR1 pharmacophore elements.',
            'REJECT': 'REJECT: Fails to meet minimum criteria for a TAAR1 drug candidate.'
        }
        tier_exp = tier_explanations.get(tier, 'Unable to generate explanation for unknown tier.')

        return {
            'activity': activity,
            'comparison': comparison,
            'lipinski': lipinski,
            'veber': veber,
            'cns_mpo': cns_mpo,
            'pharmacophore': pharmacophore,
            'safety': safety,
            'tier': tier_exp,
            'source': 'python'
        }

    def _calculate_cns_mpo(self, props: CompoundProperties) -> float:
        """Helper to calculate CNS MPO score for explanations."""
        score = 0.0
        if props.logp <= 3:
            score += 1.0
        elif props.logp <= 5:
            score += max(0, 1.0 - (props.logp - 3) * 0.5)
        if props.molecular_weight <= 360:
            score += 1.0
        elif props.molecular_weight <= 500:
            score += max(0, 1.0 - (props.molecular_weight - 360) / 140)
        if 40 <= props.tpsa <= 90:
            score += 1.0
        elif props.tpsa < 40:
            score += props.tpsa / 40
        elif props.tpsa <= 120:
            score += max(0, 1.0 - (props.tpsa - 90) / 30)
        if props.h_bond_donors <= 1:
            score += 1.0
        elif props.h_bond_donors <= 3:
            score += max(0, 1.0 - (props.h_bond_donors - 1) * 0.5)
        if props.tpsa < 60:
            score += 1.0
        elif props.tpsa < 90:
            score += 0.5
        return score

    def _prolog_reasoning(self, pic50: float, props: CompoundProperties) -> Dict[str, Any]:
        """Query Prolog knowledge base for compound assessment (Phase 1.4: Full Integration).

        Uses Prolog KB for core calculations with Python enhancement for completeness.
        Prolog provides: activity class, violations, CNS MPO, compound score, tier.
        Python adds: derived fields and formatting.
        """
        try:
            # Estimate heavy atom count from MW
            heavy_atom_count = max(1, int(props.molecular_weight / 12))

            # Query Prolog for full recommendation assessment (Phase 1.3 predicate)
            assessment_query = f"""
            full_recommendation_assessment(
                {pic50}, {props.molecular_weight}, {props.logp},
                {props.h_bond_donors}, {props.h_bond_acceptors}, {props.tpsa},
                {props.rotatable_bonds}, {props.num_basic_nitrogens}, {props.num_aromatic_rings},
                Assessment
            )
            """
            assessment_results = list(self.prolog.query(assessment_query))

            if assessment_results:
                # Parse Prolog compound term result
                assessment = assessment_results[0]['Assessment']

                # Extract values from Prolog compound term using additional queries
                # Get compound score
                score_query = f"""
                get_compound_score({pic50}, {props.molecular_weight}, {props.logp},
                    {props.h_bond_donors}, {props.h_bond_acceptors}, {props.tpsa},
                    {props.rotatable_bonds}, {props.num_basic_nitrogens}, {props.num_aromatic_rings}, Score)
                """
                score_result = list(self.prolog.query(score_query))
                compound_score = float(score_result[0]['Score']) if score_result else 0.0

                # Get recommendation tier
                tier_query = f"""
                get_recommendation_tier({pic50}, {props.molecular_weight}, {props.logp},
                    {props.h_bond_donors}, {props.h_bond_acceptors}, {props.tpsa},
                    {props.rotatable_bonds}, {props.num_basic_nitrogens}, {props.num_aromatic_rings}, Tier)
                """
                tier_result = list(self.prolog.query(tier_query))
                recommendation_tier = str(tier_result[0]['Tier']) if tier_result else 'UNKNOWN'

                # Get activity class
                activity_query = f"activity_class({pic50}, Class)"
                activity_results = list(self.prolog.query(activity_query))
                activity_class = str(activity_results[0]['Class']) if activity_results else 'unknown'

                # Get TAAR1 activity class
                taar1_query = f"get_taar1_activity_class({pic50}, Class)"
                taar1_results = list(self.prolog.query(taar1_query))
                taar1_activity_class = str(taar1_results[0]['Class']) if taar1_results else 'unknown'

                # Get development stage
                dev_query = f"get_development_stage({pic50}, {props.molecular_weight}, Stage)"
                dev_results = list(self.prolog.query(dev_query))
                development_stage = str(dev_results[0]['Stage']) if dev_results else 'unknown'

                # Get Lipinski violations
                lip_query = f"count_lipinski_violations({props.molecular_weight}, {props.logp}, {props.h_bond_donors}, {props.h_bond_acceptors}, V)"
                lip_results = list(self.prolog.query(lip_query))
                lipinski_violations = int(lip_results[0]['V']) if lip_results else 0

                # Get Veber violations
                veber_query = f"count_veber_violations({props.tpsa}, {props.rotatable_bonds}, {props.h_bond_donors}, {props.h_bond_acceptors}, V)"
                veber_results = list(self.prolog.query(veber_query))
                veber_violations = int(veber_results[0]['V']) if veber_results else 0

                # Get CNS MPO score
                cns_query = f"get_cns_mpo_score({props.molecular_weight}, {props.logp}, {props.tpsa}, {props.h_bond_donors}, Score)"
                cns_results = list(self.prolog.query(cns_query))
                cns_mpo_score = float(cns_results[0]['Score']) if cns_results else 0.0

                # Get CNS MPO class
                cns_class_query = f"get_cns_mpo_class({props.molecular_weight}, {props.logp}, {props.tpsa}, {props.h_bond_donors}, Class)"
                cns_class_results = list(self.prolog.query(cns_class_query))
                cns_mpo_class = str(cns_class_results[0]['Class']) if cns_class_results else 'unknown'

                # Get lead violations
                lead_query = f"get_lead_violations({props.molecular_weight}, {props.logp}, {props.h_bond_donors}, {props.h_bond_acceptors}, {props.rotatable_bonds}, V)"
                lead_results = list(self.prolog.query(lead_query))
                lead_violations = int(lead_results[0]['V']) if lead_results else 0

                # Get ligand efficiency metrics
                le_query = f"get_ligand_efficiency({pic50}, {heavy_atom_count}, LE)"
                le_results = list(self.prolog.query(le_query))
                ligand_efficiency = float(le_results[0]['LE']) if le_results else 0.0

                bei_query = f"get_bei({pic50}, {props.molecular_weight}, BEI)"
                bei_results = list(self.prolog.query(bei_query))
                bei = float(bei_results[0]['BEI']) if bei_results else 0.0

                lle_query = f"get_lle({pic50}, {props.logp}, LLE)"
                lle_results = list(self.prolog.query(lle_query))
                lle = float(lle_results[0]['LLE']) if lle_results else 0.0

                # Get confidence
                conf_query = f"""
                get_enhanced_confidence({props.molecular_weight}, {props.logp},
                    {props.h_bond_donors}, {props.h_bond_acceptors}, {props.tpsa},
                    {props.rotatable_bonds}, {props.num_basic_nitrogens}, {pic50}, Conf)
                """
                conf_results = list(self.prolog.query(conf_query))
                confidence = float(conf_results[0]['Conf']) if conf_results else 0.5

                # Build Lipinski violation details
                lipinski_details = []
                if props.molecular_weight > 500:
                    lipinski_details.append('MW > 500')
                if props.logp > 5:
                    lipinski_details.append('LogP > 5')
                if props.h_bond_donors > 5:
                    lipinski_details.append('HBD > 5')
                if props.h_bond_acceptors > 10:
                    lipinski_details.append('HBA > 10')

                # Check safety rules via Prolog
                pfizer_safe_query = f"is_pfizer_3_75_safe({props.logp}, {props.tpsa})"
                pfizer_results = list(self.prolog.query(pfizer_safe_query))
                pfizer_3_75_safe = len(pfizer_results) > 0

                gsk_query = f"is_gsk_4_400_compliant({props.molecular_weight}, {props.logp})"
                gsk_results = list(self.prolog.query(gsk_query))
                gsk_4_400_compliant = len(gsk_results) > 0

                # Build recommendation text
                if recommendation_tier == 'PRIORITY_CANDIDATE':
                    recommendation = 'HIGHLY RECOMMENDED: Excellent TAAR1 drug candidate'
                    reasons = f'High activity, optimal drug-like properties, TAAR1 pharmacophore, CNS MPO={cns_mpo_score:.1f}'
                elif recommendation_tier == 'HIGH_PRIORITY':
                    recommendation = 'RECOMMENDED: Strong candidate for follow-up'
                    reasons = f'Good activity (pIC50={pic50:.2f}), {lipinski_violations} Lipinski violations'
                elif recommendation_tier == 'INVESTIGATE':
                    recommendation = 'INVESTIGATE: Promising compound requiring characterization'
                    reasons = f'Score={compound_score:.1f}, needs further optimization'
                elif recommendation_tier == 'OPTIMIZE':
                    recommendation = 'REQUIRES OPTIMIZATION: Potential lead'
                    reasons = f'Has TAAR1 pharmacophore but needs potency improvement'
                elif recommendation_tier == 'DEPRIORITIZE_INACTIVE':
                    recommendation = 'NOT RECOMMENDED: Low predicted activity'
                    reasons = f'Predicted pIC50={pic50:.2f} too low for therapeutic relevance'
                elif recommendation_tier == 'DEPRIORITIZE_NO_PHARMACOPHORE':
                    recommendation = 'NOT RECOMMENDED: Missing TAAR1 pharmacophore'
                    reasons = 'Lacks basic nitrogen and/or aromatic system required for TAAR1'
                else:
                    recommendation = 'NOT RECOMMENDED: Does not meet criteria'
                    reasons = 'Multiple concerns with compound properties'

                has_pharmacophore = props.num_basic_nitrogens >= 1 and props.num_aromatic_rings >= 1

                return {
                    'activity_class': activity_class,
                    'taar1_activity_class': taar1_activity_class,
                    'development_stage': development_stage,
                    'compound_score': round(compound_score, 1),
                    'recommendation_tier': recommendation_tier,
                    'recommendation': recommendation,
                    'confidence': confidence,
                    'reasons': reasons,
                    'lipinski_violations': lipinski_violations,
                    'lipinski_details': lipinski_details,
                    'veber_violations': veber_violations,
                    'veber_compliant': veber_violations == 0,
                    'cns_mpo_score': round(cns_mpo_score, 2),
                    'cns_mpo_class': cns_mpo_class,
                    'lead_like': lead_violations == 0,
                    'lead_violations': lead_violations,
                    'pfizer_3_75_safe': pfizer_3_75_safe,
                    'gsk_4_400_compliant': gsk_4_400_compliant,
                    'ligand_efficiency': round(ligand_efficiency, 3),
                    'bei': round(bei, 2),
                    'lle': round(lle, 2),
                    'bbb_permeable': props.tpsa < 90,
                    'taar1_pharmacophore': has_pharmacophore,
                    'more_potent_than_endogenous': pic50 > 6.5,
                    'source': 'prolog'
                }

        except Exception as e:
            print(f"Prolog query error (falling back to Python): {e}")

        # Fallback to Python reasoning if Prolog fails
        return self._python_reasoning(pic50, props)

    def _python_reasoning(self, pic50: float, props: CompoundProperties) -> Dict[str, Any]:
        """Python fallback for symbolic reasoning (ENHANCED Phase 1.1)"""

        # Activity classification
        if pic50 > 8.0:
            activity_class = 'highly_active'
        elif pic50 >= 7.0:
            activity_class = 'active'
        elif pic50 >= 6.0:
            activity_class = 'moderately_active'
        elif pic50 >= 5.0:
            activity_class = 'weakly_active'
        else:
            activity_class = 'inactive'

        # Lipinski violations
        lipinski_violations = []
        if props.molecular_weight > 500:
            lipinski_violations.append('MW > 500')
        if props.logp > 5:
            lipinski_violations.append('LogP > 5')
        if props.h_bond_donors > 5:
            lipinski_violations.append('HBD > 5')
        if props.h_bond_acceptors > 10:
            lipinski_violations.append('HBA > 10')

        # NEW: Veber violations
        veber_violations = 0
        if props.rotatable_bonds > 10:
            veber_violations += 1
        if props.tpsa > 140 and (props.h_bond_donors + props.h_bond_acceptors) > 12:
            veber_violations += 1
        veber_compliant = veber_violations == 0

        # NEW: CNS MPO score calculation
        cns_mpo_score = 0.0
        # LogP component (optimal ≤ 3)
        if props.logp <= 3:
            cns_mpo_score += 1.0
        elif props.logp <= 5:
            cns_mpo_score += max(0, 1.0 - (props.logp - 3) * 0.5)
        # MW component (optimal ≤ 360)
        if props.molecular_weight <= 360:
            cns_mpo_score += 1.0
        elif props.molecular_weight <= 500:
            cns_mpo_score += max(0, 1.0 - (props.molecular_weight - 360) / 140)
        # TPSA component (optimal 40-90)
        if 40 <= props.tpsa <= 90:
            cns_mpo_score += 1.0
        elif props.tpsa < 40:
            cns_mpo_score += props.tpsa / 40
        elif props.tpsa <= 120:
            cns_mpo_score += max(0, 1.0 - (props.tpsa - 90) / 30)
        # HBD component (optimal ≤ 1)
        if props.h_bond_donors <= 1:
            cns_mpo_score += 1.0
        elif props.h_bond_donors <= 3:
            cns_mpo_score += max(0, 1.0 - (props.h_bond_donors - 1) * 0.5)
        # CNS permeability bonus
        if props.tpsa < 60:
            cns_mpo_score += 1.0
        elif props.tpsa < 90:
            cns_mpo_score += 0.5

        # CNS MPO class
        if cns_mpo_score >= 4.0:
            cns_mpo_class = 'excellent_cns_candidate'
        elif cns_mpo_score >= 3.0:
            cns_mpo_class = 'good_cns_candidate'
        elif cns_mpo_score >= 2.0:
            cns_mpo_class = 'moderate_cns_candidate'
        else:
            cns_mpo_class = 'poor_cns_candidate'

        # NEW: Lead-likeness (Rule of 3)
        lead_violations = 0
        if props.molecular_weight > 300:
            lead_violations += 1
        if props.logp > 3:
            lead_violations += 1
        if props.h_bond_donors > 3:
            lead_violations += 1
        if props.h_bond_acceptors > 3:
            lead_violations += 1
        if props.rotatable_bonds > 3:
            lead_violations += 1
        lead_like = lead_violations == 0

        # NEW: Safety rules
        pfizer_3_75_safe = not (props.logp > 3 and props.tpsa < 75)
        gsk_4_400_compliant = props.logp <= 4 and props.molecular_weight <= 400

        # TPSA category (BBB permeability)
        bbb_permeable = props.tpsa < 90

        # TAAR1 pharmacophore
        has_pharmacophore = props.num_basic_nitrogens >= 1 and props.num_aromatic_rings >= 1

        # Optimal CNS LogP
        optimal_logp = 1.0 <= props.logp <= 4.0

        # Calculate confidence (ENHANCED with new rules)
        confidence = 1.0
        confidence -= len(lipinski_violations) * 0.10
        confidence -= veber_violations * 0.10
        if not bbb_permeable:
            confidence -= 0.15
        if not has_pharmacophore:
            confidence -= 0.25
        if not optimal_logp:
            confidence -= 0.05
        if not pfizer_3_75_safe:
            confidence -= 0.10
        if cns_mpo_score < 3.0:
            confidence -= 0.10
        confidence = max(0.0, min(1.0, confidence))

        # Final recommendation (ENHANCED)
        if activity_class in ['highly_active', 'active'] and len(lipinski_violations) <= 1 and veber_compliant and bbb_permeable and has_pharmacophore and pfizer_3_75_safe:
            recommendation = 'HIGHLY RECOMMENDED: Excellent TAAR1 drug candidate'
            reasons = f'High activity, optimal drug-like properties, TAAR1 pharmacophore, CNS MPO={cns_mpo_score:.1f}'
        elif activity_class in ['highly_active', 'active'] and has_pharmacophore:
            recommendation = 'RECOMMENDED: Promising candidate with minor concerns'
            concerns = []
            if len(lipinski_violations) > 1:
                concerns.append(f'{len(lipinski_violations)} Lipinski violations')
            if not pfizer_3_75_safe:
                concerns.append('Pfizer 3/75 risk')
            if not veber_compliant:
                concerns.append('Veber violations')
            reasons = f'Active with TAAR1 pharmacophore. Concerns: {", ".join(concerns) if concerns else "minor ADMET issues"}'
        elif activity_class in ['moderately_active', 'weakly_active'] and has_pharmacophore:
            recommendation = 'REQUIRES OPTIMIZATION: Moderate activity'
            reasons = f'Has TAAR1 pharmacophore but needs potency improvement (pIC50={pic50:.2f})'
        elif not has_pharmacophore:
            recommendation = 'NOT RECOMMENDED: Missing TAAR1 pharmacophore'
            reasons = 'Lacks basic nitrogen and/or aromatic system required for TAAR1'
        else:
            recommendation = 'NOT RECOMMENDED: Low predicted activity'
            reasons = f'Predicted pIC50={pic50:.2f} too low for therapeutic relevance'

        # NEW Phase 1.2: TAAR1-specific activity classification
        if pic50 >= 8.0:
            taar1_activity_class = 'superactive'
        elif pic50 >= 7.0:
            taar1_activity_class = 'highly_active'
        elif pic50 >= 6.3:
            taar1_activity_class = 'endogenous_range'
        elif pic50 >= 5.5:
            taar1_activity_class = 'weak_modulator'
        else:
            taar1_activity_class = 'inactive'

        # NEW Phase 1.2: Development stage classification
        if pic50 >= 8.0 and props.molecular_weight <= 500:
            development_stage = 'clinical_candidate'
        elif pic50 >= 7.0 and props.molecular_weight <= 450:
            development_stage = 'lead_optimized'
        elif pic50 >= 6.0 and props.molecular_weight <= 400:
            development_stage = 'lead_compound'
        elif pic50 >= 5.0 and props.molecular_weight <= 350:
            development_stage = 'hit_compound'
        else:
            development_stage = 'screening_hit'

        # NEW Phase 1.2: Ligand efficiency metrics
        # Estimate heavy atom count from MW (approx 12 Da per heavy atom)
        heavy_atom_count = max(1, int(props.molecular_weight / 12))
        ligand_efficiency = pic50 / heavy_atom_count if heavy_atom_count > 0 else 0.0
        bei = pic50 / (props.molecular_weight / 1000) if props.molecular_weight > 0 else 0.0
        lle = pic50 - props.logp

        # NEW Phase 1.2: More potent than endogenous ligands check
        more_potent_than_endogenous = pic50 > 6.5

        # NEW Phase 1.3: Calculate compound score (0-100)
        # Activity component (0-40 points)
        activity_points = min(40, max(0, (pic50 - 4.0) * 10))
        # Drug-likeness component (0-30 points)
        drug_like_points = max(0, 30 - (len(lipinski_violations) * 5) - (veber_violations * 5))
        # CNS/Safety component (0-15 points)
        safety_bonus = 5 if pfizer_3_75_safe else 0
        cns_safety_points = min(15, (cns_mpo_score * 2) + safety_bonus)
        # Pharmacophore component (0-15 points)
        n_points = 7 if props.num_basic_nitrogens >= 1 else 0
        ar_points = 5 if props.num_aromatic_rings >= 1 else 0
        logp_points = 3 if optimal_logp else 0
        pharm_points = n_points + ar_points + logp_points
        compound_score = activity_points + drug_like_points + cns_safety_points + pharm_points

        # NEW Phase 1.3: Assign recommendation tier
        if compound_score >= 85 and pic50 >= 7.0 and len(lipinski_violations) <= 1 and has_pharmacophore:
            recommendation_tier = 'PRIORITY_CANDIDATE'
        elif compound_score >= 70 and pic50 >= 6.5 and len(lipinski_violations) <= 2 and has_pharmacophore:
            recommendation_tier = 'HIGH_PRIORITY'
        elif compound_score >= 55 and pic50 >= 6.0 and has_pharmacophore:
            recommendation_tier = 'INVESTIGATE'
        elif compound_score >= 40 and has_pharmacophore:
            recommendation_tier = 'OPTIMIZE'
        elif pic50 < 5.0:
            recommendation_tier = 'DEPRIORITIZE_INACTIVE'
        elif not has_pharmacophore:
            recommendation_tier = 'DEPRIORITIZE_NO_PHARMACOPHORE'
        else:
            recommendation_tier = 'REJECT'

        return {
            'activity_class': activity_class,
            'taar1_activity_class': taar1_activity_class,
            'development_stage': development_stage,
            'compound_score': round(compound_score, 1),
            'recommendation_tier': recommendation_tier,
            'recommendation': recommendation,
            'confidence': confidence,
            'reasons': reasons,
            'lipinski_violations': len(lipinski_violations),
            'lipinski_details': lipinski_violations,
            'veber_violations': veber_violations,
            'veber_compliant': veber_compliant,
            'cns_mpo_score': round(cns_mpo_score, 2),
            'cns_mpo_class': cns_mpo_class,
            'lead_like': lead_like,
            'lead_violations': lead_violations,
            'pfizer_3_75_safe': pfizer_3_75_safe,
            'gsk_4_400_compliant': gsk_4_400_compliant,
            'ligand_efficiency': round(ligand_efficiency, 3),
            'bei': round(bei, 2),
            'lle': round(lle, 2),
            'bbb_permeable': bbb_permeable,
            'taar1_pharmacophore': has_pharmacophore,
            'more_potent_than_endogenous': more_potent_than_endogenous,
            'source': 'python'
        }

    def predict(self, smiles: str) -> Optional[HybridResult]:
        """
        Complete hybrid prediction pipeline.

        Args:
            smiles: SMILES string of compound

        Returns:
            HybridResult with complete assessment
        """
        # Extract properties for Prolog
        props = self.extract_properties(smiles)
        if props is None:
            print(f"Error: Could not parse SMILES: {smiles}")
            return None

        # Extract ML features
        features = self.extract_ml_features(smiles)
        if features is None:
            print(f"Error: Could not extract features for: {smiles}")
            return None

        # ML prediction
        try:
            pic50 = self.predict_activity(features)
        except Exception as e:
            print(f"Error in ML prediction: {e}")
            return None

        # Symbolic reasoning
        reasoning = self.symbolic_reasoning(pic50, props)

        # Phase 1.5: Generate explanations
        tier = reasoning.get('recommendation_tier', 'UNKNOWN')
        explanations = self.generate_explanations(pic50, props, tier)

        # Convert pIC50 to IC50 in nM
        ic50_nm = 10 ** (9 - pic50)

        # TPSA category
        if props.tpsa < 60:
            tpsa_cat = 'excellent'
        elif props.tpsa < 90:
            tpsa_cat = 'good'
        elif props.tpsa < 140:
            tpsa_cat = 'moderate'
        else:
            tpsa_cat = 'poor'

        return HybridResult(
            smiles=smiles,
            predicted_pic50=round(pic50, 3),
            predicted_ic50_nm=round(ic50_nm, 2),
            activity_class=reasoning.get('activity_class', 'unknown'),
            taar1_activity_class=reasoning.get('taar1_activity_class', 'unknown'),
            development_stage=reasoning.get('development_stage', 'unknown'),
            # Phase 1.3: Tiered recommendation system
            compound_score=reasoning.get('compound_score', 0.0),
            recommendation_tier=reasoning.get('recommendation_tier', 'UNKNOWN'),
            lipinski_violations=reasoning['lipinski_violations'],
            lipinski_details=reasoning.get('lipinski_details', []),
            veber_violations=reasoning.get('veber_violations', 0),
            veber_compliant=reasoning.get('veber_compliant', True),
            cns_mpo_score=reasoning.get('cns_mpo_score', 0.0),
            cns_mpo_class=reasoning.get('cns_mpo_class', 'unknown'),
            lead_like=reasoning.get('lead_like', False),
            lead_violations=reasoning.get('lead_violations', 0),
            pfizer_3_75_safe=reasoning.get('pfizer_3_75_safe', True),
            gsk_4_400_compliant=reasoning.get('gsk_4_400_compliant', True),
            ligand_efficiency=reasoning.get('ligand_efficiency', 0.0),
            bei=reasoning.get('bei', 0.0),
            lle=reasoning.get('lle', 0.0),
            tpsa_category=tpsa_cat,
            bbb_permeable=reasoning.get('bbb_permeable', props.tpsa < 90),
            taar1_pharmacophore=reasoning.get('taar1_pharmacophore', True),
            more_potent_than_endogenous=reasoning.get('more_potent_than_endogenous', False),
            recommendation=reasoning['recommendation'],
            confidence=round(reasoning['confidence'], 3),
            reasons=reasoning['reasons'],
            properties={
                'MW': round(props.molecular_weight, 2),
                'LogP': round(props.logp, 2),
                'HBD': props.h_bond_donors,
                'HBA': props.h_bond_acceptors,
                'TPSA': round(props.tpsa, 2),
                'RotBonds': props.rotatable_bonds,
                'AromaticRings': props.num_aromatic_rings,
                'BasicNitrogens': props.num_basic_nitrogens,
                'reasoning_source': reasoning.get('source', 'unknown')
            },
            # Phase 1.5: Natural language explanations
            explanations=explanations
        )

    def generate_report(self, result: HybridResult) -> str:
        """Generate formatted text report for a prediction result (ENHANCED Phase 1.1 + 1.2 + 1.3)"""

        report = []
        report.append("=" * 70)
        report.append("TAAR1 HYBRID AI DRUG CANDIDATE ASSESSMENT")
        report.append("=" * 70)
        report.append("")
        report.append(f"SMILES: {result.smiles}")
        report.append("")
        # Phase 1.3: Prominent recommendation tier display
        report.append("-" * 70)
        tier_display = result.recommendation_tier.replace('_', ' ')
        report.append(f">>> RECOMMENDATION TIER: {tier_display} <<<")
        report.append(f">>> COMPOUND SCORE: {result.compound_score:.1f}/100 <<<")
        report.append("-" * 70)
        report.append("")
        report.append("-" * 70)
        report.append("ML PREDICTION")
        report.append("-" * 70)
        report.append(f"  Predicted pIC50: {result.predicted_pic50:.3f}")
        report.append(f"  Predicted IC50:  {result.predicted_ic50_nm:.2f} nM")
        report.append(f"  Activity Class:  {result.activity_class.upper()}")
        report.append(f"  TAAR1 Class:     {result.taar1_activity_class.upper()}")
        report.append(f"  Dev. Stage:      {result.development_stage.replace('_', ' ').title()}")
        report.append(f"  vs Endogenous:   {'MORE POTENT ✓' if result.more_potent_than_endogenous else 'Less potent'}")
        report.append("")
        report.append("-" * 70)
        report.append("MOLECULAR PROPERTIES")
        report.append("-" * 70)
        for key, val in result.properties.items():
            report.append(f"  {key}: {val}")
        report.append("")
        report.append("-" * 70)
        report.append("LIGAND EFFICIENCY METRICS (Phase 1.2)")
        report.append("-" * 70)
        le_status = '✓ Good' if result.ligand_efficiency >= 0.3 else '✗ Low'
        bei_status = '✓ Good' if result.bei >= 14 else '✗ Low'
        lle_status = '✓ Good' if result.lle >= 5 else '✗ Low'
        report.append(f"  Ligand Eff (LE):  {result.ligand_efficiency:.3f} {le_status}")
        report.append(f"  Binding Eff (BEI): {result.bei:.2f} {bei_status}")
        report.append(f"  Lipoph Eff (LLE): {result.lle:.2f} {lle_status}")
        report.append("")
        report.append("-" * 70)
        report.append("DRUG-LIKENESS ASSESSMENT")
        report.append("-" * 70)
        report.append(f"  Lipinski RO5:     {result.lipinski_violations}/4 violations")
        if result.lipinski_details:
            for v in result.lipinski_details:
                report.append(f"    - {v}")
        else:
            report.append("    ✓ Fully compliant")
        report.append(f"  Veber Rules:      {result.veber_violations}/2 violations {'✓' if result.veber_compliant else '✗'}")
        report.append(f"  Lead-like (RO3):  {result.lead_violations}/5 violations {'✓' if result.lead_like else '✗'}")
        report.append("")
        report.append("-" * 70)
        report.append("CNS DRUG-LIKENESS")
        report.append("-" * 70)
        report.append(f"  CNS MPO Score:    {result.cns_mpo_score:.2f}/5.0 ({result.cns_mpo_class})")
        report.append(f"  TPSA Category:    {result.tpsa_category.upper()}")
        report.append(f"  BBB Permeable:    {'Yes ✓' if result.bbb_permeable else 'No ✗'}")
        report.append("")
        report.append("-" * 70)
        report.append("SAFETY ASSESSMENT")
        report.append("-" * 70)
        report.append(f"  Pfizer 3/75:      {'SAFE ✓' if result.pfizer_3_75_safe else 'RISK ✗ (LogP>3, TPSA<75)'}")
        report.append(f"  GSK 4/400:        {'PASS ✓' if result.gsk_4_400_compliant else 'FAIL ✗'}")
        report.append("")
        report.append("-" * 70)
        report.append("TAAR1 PHARMACOPHORE")
        report.append("-" * 70)
        report.append(f"  Basic Nitrogen:   {'Present ✓' if result.properties.get('BasicNitrogens', 0) >= 1 else 'Missing ✗'}")
        report.append(f"  Aromatic Rings:   {'Present ✓' if result.properties.get('AromaticRings', 0) >= 1 else 'Missing ✗'}")
        report.append(f"  Pharmacophore:    {'Complete ✓' if result.taar1_pharmacophore else 'Incomplete ✗'}")
        report.append("")
        report.append("-" * 70)
        report.append("COMPOUND SCORE BREAKDOWN (Phase 1.3)")
        report.append("-" * 70)
        # Reconstruct score components for display
        activity_pts = min(40, max(0, (result.predicted_pic50 - 4.0) * 10))
        druglike_pts = max(0, 30 - (result.lipinski_violations * 5) - (result.veber_violations * 5))
        safety_bonus = 5 if result.pfizer_3_75_safe else 0
        cns_safety_pts = min(15, (result.cns_mpo_score * 2) + safety_bonus)
        n_pts = 7 if result.properties.get('BasicNitrogens', 0) >= 1 else 0
        ar_pts = 5 if result.properties.get('AromaticRings', 0) >= 1 else 0
        logp = result.properties.get('LogP', 0)
        logp_pts = 3 if 1.0 <= logp <= 4.0 else 0
        pharm_pts = n_pts + ar_pts + logp_pts
        report.append(f"  Activity Points:    {activity_pts:.1f}/40")
        report.append(f"  Drug-likeness:      {druglike_pts:.1f}/30")
        report.append(f"  CNS/Safety:         {cns_safety_pts:.1f}/15")
        report.append(f"  Pharmacophore:      {pharm_pts:.1f}/15")
        report.append(f"  ─────────────────────────")
        report.append(f"  TOTAL SCORE:        {result.compound_score:.1f}/100")
        report.append("")
        report.append("-" * 70)
        report.append("FINAL RECOMMENDATION")
        report.append("-" * 70)
        report.append(f"  Tier: {result.recommendation_tier.replace('_', ' ')}")
        report.append(f"  {result.recommendation}")
        report.append(f"  Confidence: {result.confidence:.1%}")
        report.append(f"  Rationale: {result.reasons}")
        report.append("")

        # Phase 1.5: Detailed Explanations Section
        if result.explanations:
            report.append("-" * 70)
            report.append("DETAILED EXPLANATIONS (Phase 1.5)")
            report.append("-" * 70)
            report.append("")
            report.append("ACTIVITY ASSESSMENT:")
            report.append(f"  {result.explanations.get('activity', 'N/A')}")
            report.append(f"  {result.explanations.get('comparison', '')}")
            report.append("")
            report.append("DRUG-LIKENESS:")
            report.append(f"  {result.explanations.get('lipinski', 'N/A')}")
            report.append(f"  {result.explanations.get('veber', '')}")
            report.append("")
            report.append("CNS PENETRATION:")
            report.append(f"  {result.explanations.get('cns_mpo', 'N/A')}")
            report.append("")
            report.append("TAAR1 PHARMACOPHORE:")
            report.append(f"  {result.explanations.get('pharmacophore', 'N/A')}")
            report.append("")
            report.append("SAFETY PROFILE:")
            report.append(f"  {result.explanations.get('safety', 'N/A')}")
            report.append("")
            report.append("OVERALL ASSESSMENT:")
            report.append(f"  {result.explanations.get('tier', 'N/A')}")
            report.append("")
            report.append(f"[Explanation source: {result.explanations.get('source', 'unknown')}]")

        report.append(f"[Reasoning source: {result.properties.get('reasoning_source', 'python')}]")
        report.append("=" * 70)

        return "\n".join(report)

    def to_json(self, result: HybridResult) -> str:
        """Convert result to JSON string"""
        return json.dumps(asdict(result), indent=2)

# ==============================================================================
# CONVENIENCE FUNCTIONS
# ==============================================================================

def predict_compound(smiles: str) -> Optional[HybridResult]:
    """Quick prediction for a single compound"""
    system = HybridInferenceSystem()
    return system.predict(smiles)

def predict_batch(smiles_list: List[str]) -> List[HybridResult]:
    """Predict multiple compounds"""
    system = HybridInferenceSystem()
    results = []
    for smiles in smiles_list:
        result = system.predict(smiles)
        if result:
            results.append(result)
    return results

# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == "__main__":
    # Test with known TAAR1 ligands
    test_compounds = [
        ("NCCc1ccccc1", "Phenethylamine (endogenous TAAR1 agonist)"),
        ("NCCc1ccc(O)cc1", "Tyramine (endogenous)"),
        ("c1ccc2[nH]ccc2c1CCN", "Tryptamine (endogenous)"),
    ]

    print("Initializing Hybrid Inference System...")
    system = HybridInferenceSystem()

    for smiles, name in test_compounds:
        print(f"\n{'='*70}")
        print(f"Testing: {name}")
        print(f"{'='*70}")

        result = system.predict(smiles)
        if result:
            print(system.generate_report(result))
        else:
            print(f"Failed to process: {smiles}")
