% ==============================================================================
% TAAR1 Drug Discovery Knowledge Base
% ==============================================================================
% COMP3742 Assignment 2 - Hybrid AI System
% Student: Hassan Almosa (Alia0024)
%
% This Prolog knowledge base encodes pharmaceutical rules for drug candidacy
% assessment, combining Lipinski's Rule of Five, ADMET properties, and
% TAAR1-specific pharmacophore requirements.
% ==============================================================================

% ------------------------------------------------------------------------------
% 1. LIPINSKI'S RULE OF FIVE (Oral Bioavailability)
% ------------------------------------------------------------------------------
% A compound is likely to be orally bioavailable if it satisfies Lipinski's
% Rule of Five. Each violation reduces the probability of good oral absorption.
%
% Reference: Lipinski, C. A. et al. (1997). Adv. Drug Deliv. Rev., 23(1-3), 3-25.

% Individual Lipinski criteria
lipinski_mw(MW) :- MW =< 500.
lipinski_logp(LogP) :- LogP =< 5.
lipinski_hbd(HBD) :- HBD =< 5.
lipinski_hba(HBA) :- HBA =< 10.

% Check Lipinski's Rule of Five violations
% Returns number of violations (0-4)
count_lipinski_violations(MW, LogP, HBD, HBA, Violations) :-
    ( lipinski_mw(MW) -> V1 = 0 ; V1 = 1 ),
    ( lipinski_logp(LogP) -> V2 = 0 ; V2 = 1 ),
    ( lipinski_hbd(HBD) -> V3 = 0 ; V3 = 1 ),
    ( lipinski_hba(HBA) -> V4 = 0 ; V4 = 1 ),
    Violations is V1 + V2 + V3 + V4.

% Overall Lipinski compliance
% Compounds with 0-1 violations are considered drug-like
lipinski_compliant(MW, LogP, HBD, HBA) :-
    count_lipinski_violations(MW, LogP, HBD, HBA, Violations),
    Violations =< 1.

% ------------------------------------------------------------------------------
% 2. VEBER RULES (Oral Bioavailability)
% ------------------------------------------------------------------------------
% Reference: Veber et al. (2002). J. Med. Chem., 45(12), 2615-2623.
% Compounds with ≤10 rotatable bonds AND (TPSA ≤140 OR H-bond count ≤12)
% have >10-fold higher oral bioavailability.

% Veber Rule 1: Rotatable bonds ≤ 10
veber_rotatable_bonds(RotBonds) :- RotBonds =< 10.

% Veber Rule 2: TPSA ≤ 140 Å² OR H-bond count (HBD + HBA) ≤ 12
veber_polar_surface(TPSA, _HBD, _HBA) :-
    TPSA =< 140.
veber_polar_surface(_TPSA, HBD, HBA) :-
    TotalHB is HBD + HBA,
    TotalHB =< 12.

% Full Veber compliance (both rules satisfied)
veber_compliant(TPSA, RotBonds, HBD, HBA) :-
    veber_rotatable_bonds(RotBonds),
    veber_polar_surface(TPSA, HBD, HBA).

% Count Veber violations (0-2)
count_veber_violations(TPSA, RotBonds, HBD, HBA, Violations) :-
    ( veber_rotatable_bonds(RotBonds) -> V1 = 0 ; V1 = 1 ),
    ( veber_polar_surface(TPSA, HBD, HBA) -> V2 = 0 ; V2 = 1 ),
    Violations is V1 + V2.

% ------------------------------------------------------------------------------
% 3. CNS MPO (Multi-Parameter Optimization)
% ------------------------------------------------------------------------------
% Reference: Wager et al. (2010). ACS Chem. Neurosci., 1(6), 435-449.
% Score 0-6 (higher = better CNS drug-likeness)
% Desirable score ≥ 4 for CNS drug candidates

% Individual CNS MPO component scores (each 0-1)

% LogP desirability: optimal ≤ 3
cns_mpo_logp_score(LogP, Score) :-
    ( LogP =< 3 -> Score = 1.0
    ; LogP =< 5 -> Score is 1.0 - ((LogP - 3) * 0.5)
    ; Score = 0.0
    ).

% MW desirability: optimal ≤ 360
cns_mpo_mw_score(MW, Score) :-
    ( MW =< 360 -> Score = 1.0
    ; MW =< 500 -> Score is 1.0 - ((MW - 360) / 140)
    ; Score = 0.0
    ).

% TPSA desirability: optimal 40-90 Å²
cns_mpo_tpsa_score(TPSA, Score) :-
    ( TPSA >= 40, TPSA =< 90 -> Score = 1.0
    ; TPSA < 40 -> Score is TPSA / 40
    ; TPSA =< 120 -> Score is 1.0 - ((TPSA - 90) / 30)
    ; Score = 0.0
    ).

% HBD desirability: optimal ≤ 1
cns_mpo_hbd_score(HBD, Score) :-
    ( HBD =< 1 -> Score = 1.0
    ; HBD =< 3 -> Score is 1.0 - ((HBD - 1) * 0.5)
    ; Score = 0.0
    ).

% pKa desirability: optimal 7.5-10.5 (for basic nitrogen)
cns_mpo_pka_score(PKa, Score) :-
    ( PKa >= 7.5, PKa =< 10.5 -> Score = 1.0
    ; PKa >= 6.5, PKa < 7.5 -> Score is (PKa - 6.5)
    ; PKa > 10.5, PKa =< 11.5 -> Score is 1.0 - (PKa - 10.5)
    ; Score = 0.0
    ).

% Calculate total CNS MPO score (5 parameters, score 0-5)
% Note: pKa often unavailable, using approximation based on basic nitrogen
calculate_cns_mpo_score(MW, LogP, TPSA, HBD, TotalScore) :-
    cns_mpo_logp_score(LogP, S1),
    cns_mpo_mw_score(MW, S2),
    cns_mpo_tpsa_score(TPSA, S3),
    cns_mpo_hbd_score(HBD, S4),
    % Approximate CNS permeability bonus based on TPSA
    ( TPSA < 60 -> S5 = 1.0 ; TPSA < 90 -> S5 = 0.5 ; S5 = 0.0 ),
    TotalScore is S1 + S2 + S3 + S4 + S5.

% CNS MPO classification based on total score
cns_mpo_class(Score, Class) :-
    ( Score >= 4.0 -> Class = 'excellent_cns_candidate'
    ; Score >= 3.0 -> Class = 'good_cns_candidate'
    ; Score >= 2.0 -> Class = 'moderate_cns_candidate'
    ; Class = 'poor_cns_candidate'
    ).

% Check if CNS MPO compliant (score ≥ 4)
cns_mpo_compliant(MW, LogP, TPSA, HBD) :-
    calculate_cns_mpo_score(MW, LogP, TPSA, HBD, Score),
    Score >= 4.0.

% ------------------------------------------------------------------------------
% 4. LEAD-LIKENESS (Rule of 3)
% ------------------------------------------------------------------------------
% Reference: Congreve et al. (2003). Drug Discov. Today, 8(19), 876-877.
% Stricter criteria for fragment-based drug discovery leads

lead_like_mw(MW) :- MW =< 300.
lead_like_logp(LogP) :- LogP =< 3.
lead_like_hbd(HBD) :- HBD =< 3.
lead_like_hba(HBA) :- HBA =< 3.
lead_like_rotbonds(RotBonds) :- RotBonds =< 3.

% Full lead-likeness compliance
lead_like(MW, LogP, HBD, HBA, RotBonds) :-
    lead_like_mw(MW),
    lead_like_logp(LogP),
    lead_like_hbd(HBD),
    lead_like_hba(HBA),
    lead_like_rotbonds(RotBonds).

% Count lead-likeness violations (0-5)
count_lead_violations(MW, LogP, HBD, HBA, RotBonds, Violations) :-
    ( lead_like_mw(MW) -> V1 = 0 ; V1 = 1 ),
    ( lead_like_logp(LogP) -> V2 = 0 ; V2 = 1 ),
    ( lead_like_hbd(HBD) -> V3 = 0 ; V3 = 1 ),
    ( lead_like_hba(HBA) -> V4 = 0 ; V4 = 1 ),
    ( lead_like_rotbonds(RotBonds) -> V5 = 0 ; V5 = 1 ),
    Violations is V1 + V2 + V3 + V4 + V5.

% ------------------------------------------------------------------------------
% 5. SAFETY RULES
% ------------------------------------------------------------------------------

% Pfizer 3/75 Rule (Toxicity Risk)
% Reference: Hughes et al. (2008). Bioorg. Med. Chem. Lett., 18(17), 4872-4875.
% LogP > 3 AND TPSA < 75 Å² correlates with increased toxicity risk
pfizer_3_75_risk(LogP, TPSA) :-
    LogP > 3,
    TPSA < 75.

pfizer_3_75_safe(LogP, TPSA) :-
    \+ pfizer_3_75_risk(LogP, TPSA).

% GSK 4/400 Rule (Safety Profile)
% Reference: Gleeson (2008). J. Med. Chem., 51(4), 817-834.
% LogP ≤ 4 AND MW ≤ 400 => better ADMET and safety profile
gsk_4_400_compliant(MW, LogP) :-
    LogP =< 4,
    MW =< 400.

% ------------------------------------------------------------------------------
% 6. ADMET PROPERTIES
% ------------------------------------------------------------------------------
% Absorption, Distribution, Metabolism, Excretion, Toxicity properties

% Topological Polar Surface Area (TPSA)
% Good oral bioavailability: TPSA < 140 Å²
% BBB permeability (CNS drugs): TPSA < 90 Å²
tpsa_oral_bioavailable(TPSA) :- TPSA < 140.
tpsa_bbb_permeable(TPSA) :- TPSA < 90.

% Rotatable Bonds (Flexibility)
% High flexibility (>10) can reduce oral bioavailability
low_rotatable_bonds(RotBonds) :- RotBonds =< 10.

% Aromatic Rings
% Most drugs have 1-3 aromatic rings
% TAAR1 ligands typically contain aromatic systems
has_aromatic_rings(AromaticRings) :- AromaticRings >= 1, AromaticRings =< 3.

% Number of Rings
% Compounds with 0 or >5 rings may have issues
reasonable_ring_count(NumRings) :- NumRings >= 1, NumRings =< 5.

% Fraction of sp3 carbons (Fsp3)
% Higher Fsp3 correlates with better drug-likeness
% Fsp3 > 0.42 is favorable
good_fsp3(Fsp3) :- Fsp3 > 0.42.

% Synthetic Accessibility Score (1-10, lower is easier)
% SAS < 6 indicates reasonably synthesizable
synthetically_accessible(SAS) :- SAS < 6.

% ------------------------------------------------------------------------------
% 7. TAAR1-SPECIFIC PHARMACOPHORE REQUIREMENTS
% ------------------------------------------------------------------------------
% TAAR1 is an aminergic GPCR with specific structural requirements
%
% Known TAAR1 ligands (endogenous):
% - Phenethylamine (PEA): basic amine + phenyl ring
% - Tyramine: basic amine + para-hydroxyphenyl
% - Tryptamine: basic amine + indole
%
% Pharmacophore requirements:
% 1. Basic nitrogen (primary or secondary amine)
% 2. Aromatic ring system within 2-4 Å of nitrogen
% 3. Moderate lipophilicity (LogP 1-4 optimal for CNS penetration)

% Basic nitrogen requirement (primary or secondary amines preferred)
has_basic_nitrogen(NumBasicNitrogens) :- NumBasicNitrogens >= 1.

% Aromatic pharmacophore
% Distance from nitrogen to aromatic centroid should be 2-4 Å
% (This is calculated as a descriptor in feature engineering)
nitrogen_aromatic_distance_ok(Dist) :-
    Dist >= 2.0,
    Dist =< 4.5.

% Lipophilicity for CNS penetration
% TAAR1 is a CNS target, so moderate LogP is needed
% Too low: poor BBB penetration
% Too high: promiscuity and toxicity risk
optimal_logp_for_cns(LogP) :- LogP >= 1.0, LogP =< 4.0.

% ------------------------------------------------------------------------------
% 8. ACTIVITY CLASSIFICATION (ENHANCED Phase 1.2)
% ------------------------------------------------------------------------------
% Based on pChEMBL values (equivalent to pIC50)
% pChEMBL = -log10(IC50 in M)
%
% Activity classes:
% - Highly active: pChEMBL > 8.0 (IC50 < 10 nM)
% - Active: pChEMBL 7.0-8.0 (IC50 10-100 nM)
% - Moderately active: pChEMBL 6.0-7.0 (IC50 100-1000 nM)
% - Weakly active: pChEMBL 5.0-6.0 (IC50 1-10 μM)
% - Inactive: pChEMBL < 5.0 (IC50 > 10 μM)

activity_class(PredictedActivity, Class) :-
    ( PredictedActivity > 8.0 -> Class = 'highly_active'
    ; PredictedActivity >= 7.0 -> Class = 'active'
    ; PredictedActivity >= 6.0 -> Class = 'moderately_active'
    ; PredictedActivity >= 5.0 -> Class = 'weakly_active'
    ; Class = 'inactive'
    ).

% Potency bin predicates for explicit thresholds
is_nanomolar_potent(PIC50) :- PIC50 >= 7.0.    % IC50 < 100 nM
is_submicromolar_potent(PIC50) :- PIC50 >= 6.0. % IC50 < 1 μM
is_micromolar_potent(PIC50) :- PIC50 >= 5.0.   % IC50 < 10 μM

% Drug development stage classification
% Reference: Hughes et al. (2011). Bioorg. Med. Chem., 19(7), 2244-2263.
development_stage(PIC50, MW, Stage) :-
    ( PIC50 >= 8.0, MW =< 500 -> Stage = 'clinical_candidate'
    ; PIC50 >= 7.0, MW =< 450 -> Stage = 'lead_optimized'
    ; PIC50 >= 6.0, MW =< 400 -> Stage = 'lead_compound'
    ; PIC50 >= 5.0, MW =< 350 -> Stage = 'hit_compound'
    ; Stage = 'screening_hit'
    ).

% ------------------------------------------------------------------------------
% LIGAND EFFICIENCY METRICS
% ------------------------------------------------------------------------------
% These metrics normalize activity by molecular size
% IMPORTANT: These require known pIC50, so they are for validation only
% (Cannot use as ML features - circular dependency)

% Ligand Efficiency (LE)
% LE = pIC50 / Heavy Atom Count
% Good LE >= 0.3 kcal/mol/HA
calculate_ligand_efficiency(PIC50, HeavyAtomCount, LE) :-
    HeavyAtomCount > 0,
    LE is PIC50 / HeavyAtomCount.

good_ligand_efficiency(LE) :- LE >= 0.3.
excellent_ligand_efficiency(LE) :- LE >= 0.4.

% Binding Efficiency Index (BEI)
% BEI = pIC50 / (MW / 1000)
% Good BEI >= 14
calculate_bei(PIC50, MW, BEI) :-
    MW > 0,
    BEI is PIC50 / (MW / 1000).

good_bei(BEI) :- BEI >= 14.
excellent_bei(BEI) :- BEI >= 20.

% Lipophilic Ligand Efficiency (LLE/LipE)
% LLE = pIC50 - LogP
% Good LLE >= 5
calculate_lle(PIC50, LogP, LLE) :-
    LLE is PIC50 - LogP.

good_lle(LLE) :- LLE >= 5.
excellent_lle(LLE) :- LLE >= 7.

% Surface Efficiency Index (SEI)
% SEI = pIC50 / (PSA / 100)
% Good SEI >= 6
calculate_sei(PIC50, PSA, SEI) :-
    PSA > 0,
    SEI is PIC50 / (PSA / 100).

good_sei(SEI) :- SEI >= 6.

% ------------------------------------------------------------------------------
% ACTIVITY CLIFF DETECTION (Conceptual)
% ------------------------------------------------------------------------------
% Activity cliff: structurally similar compounds with large activity difference
% Definition: >100-fold difference in potency (>2 pIC50 units)

is_activity_cliff_pair(PIC50_1, PIC50_2, Similarity) :-
    Similarity >= 0.85,  % Tanimoto similarity threshold
    DeltaPIC50 is abs(PIC50_1 - PIC50_2),
    DeltaPIC50 >= 2.0.

% Classify the significance of activity difference
activity_difference_class(DeltaPIC50, Class) :-
    ( DeltaPIC50 >= 3.0 -> Class = 'dramatic_cliff'     % >1000-fold
    ; DeltaPIC50 >= 2.0 -> Class = 'significant_cliff'  % >100-fold
    ; DeltaPIC50 >= 1.0 -> Class = 'moderate_difference' % >10-fold
    ; Class = 'similar_activity'
    ).

% ------------------------------------------------------------------------------
% TAAR1-SPECIFIC ACTIVITY THRESHOLDS
% ------------------------------------------------------------------------------
% Based on literature values for known TAAR1 ligands
% Reference: Bunzow et al. (2001). Mol Pharmacol., 60(6), 1181-1188.
%
% Endogenous ligands (reference):
% - Phenethylamine: pEC50 ~6.5 (partial agonist)
% - Tyramine: pEC50 ~6.3 (partial agonist)
% - Tryptamine: pEC50 ~6.1 (partial agonist)

% TAAR1-specific activity classification
taar1_activity_class(PIC50, Class) :-
    ( PIC50 >= 8.0 -> Class = 'superactive'           % Better than known drugs
    ; PIC50 >= 7.0 -> Class = 'highly_active'         % Drug-like potency
    ; PIC50 >= 6.3 -> Class = 'endogenous_range'      % Similar to endogenous ligands
    ; PIC50 >= 5.5 -> Class = 'weak_modulator'
    ; Class = 'inactive'
    ).

% Check if more potent than endogenous ligands
more_potent_than_endogenous(PIC50) :- PIC50 > 6.5.

% Selectivity classification (would need data for other TAARs)
% Placeholder for selectivity rules
selectivity_ratio(PIC50_TAAR1, PIC50_Other, Ratio) :-
    Ratio is 10 ** (PIC50_TAAR1 - PIC50_Other).

is_selective(Ratio) :- Ratio >= 10.     % 10-fold selective
is_highly_selective(Ratio) :- Ratio >= 100.  % 100-fold selective

% ------------------------------------------------------------------------------
% 9. DRUG-LIKENESS ASSESSMENT
% ------------------------------------------------------------------------------
% Comprehensive drug-likeness combining multiple criteria

% Basic drug-likeness (Lipinski + ADMET)
drug_like(MW, LogP, HBD, HBA, TPSA, RotBonds) :-
    lipinski_compliant(MW, LogP, HBD, HBA),
    tpsa_oral_bioavailable(TPSA),
    low_rotatable_bonds(RotBonds).

% CNS drug-likeness (for TAAR1)
% Stricter TPSA requirement for BBB penetration
cns_drug_like(MW, LogP, HBD, HBA, TPSA, RotBonds) :-
    lipinski_compliant(MW, LogP, HBD, HBA),
    tpsa_bbb_permeable(TPSA),
    low_rotatable_bonds(RotBonds),
    optimal_logp_for_cns(LogP).

% TAAR1-specific drug-likeness
taar1_drug_like(MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, AromaticRings) :-
    cns_drug_like(MW, LogP, HBD, HBA, TPSA, RotBonds),
    has_basic_nitrogen(NumBasicNitrogens),
    has_aromatic_rings(AromaticRings).

% ------------------------------------------------------------------------------
% 10. FINAL RECOMMENDATION SYSTEM (ENHANCED Phase 1.3)
% ------------------------------------------------------------------------------
% Multi-factor weighted scoring combining ML prediction with comprehensive rule-based assessment
%
% Recommendation Tiers:
% - PRIORITY CANDIDATE: pIC50 ≥ 7.0, all rules pass, CNS MPO ≥ 4
% - HIGH PRIORITY: pIC50 ≥ 6.5, ≤1 Lipinski violation, TAAR1 pharmacophore
% - INVESTIGATE: pIC50 ≥ 6.0, TAAR1 pharmacophore present
% - OPTIMIZE: Has potential but needs improvement
% - DEPRIORITIZE: Low activity or missing key features
% - REJECT: Fails critical criteria

% ENHANCED confidence calculation using all Phase 1.1 + 1.2 rules
calculate_confidence_enhanced(MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, PIC50, Confidence) :-
    % Lipinski score (max 0.20)
    count_lipinski_violations(MW, LogP, HBD, HBA, LipinskiViol),
    LipinskiScore is max(0, 0.20 - (LipinskiViol * 0.05)),

    % Veber score (max 0.10)
    count_veber_violations(TPSA, RotBonds, HBD, HBA, VeberViol),
    VeberScore is max(0, 0.10 - (VeberViol * 0.05)),

    % CNS MPO score (max 0.15)
    calculate_cns_mpo_score(MW, LogP, TPSA, HBD, CNSMPO),
    CNSMPOScore is min(0.15, CNSMPO * 0.03),

    % Safety score (max 0.15)
    ( pfizer_3_75_safe(LogP, TPSA) -> SafetyScore1 = 0.075 ; SafetyScore1 = 0 ),
    ( gsk_4_400_compliant(MW, LogP) -> SafetyScore2 = 0.075 ; SafetyScore2 = 0 ),
    SafetyScore is SafetyScore1 + SafetyScore2,

    % TAAR1 pharmacophore score (max 0.20)
    ( has_basic_nitrogen(NumBasicNitrogens) -> NitrogenScore = 0.10 ; NitrogenScore = 0 ),
    ( has_aromatic_rings(1) -> AromaticScore = 0.05 ; AromaticScore = 0 ),
    ( optimal_logp_for_cns(LogP) -> LogPCNSScore = 0.05 ; LogPCNSScore = 0 ),
    PharmacophoreScore is NitrogenScore + AromaticScore + LogPCNSScore,

    % Activity score (max 0.20)
    ActivityScore is min(0.20, max(0, (PIC50 - 5.0) * 0.067)),

    % Sum all scores
    TotalScore is LipinskiScore + VeberScore + CNSMPOScore + SafetyScore + PharmacophoreScore + ActivityScore,
    Confidence is max(0.0, min(1.0, TotalScore)).

% Legacy confidence calculation for backward compatibility
calculate_confidence(MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, Confidence) :-
    count_lipinski_violations(MW, LogP, HBD, HBA, LipinskiViolations),
    ( tpsa_bbb_permeable(TPSA) -> TPSAScore = 1 ; TPSAScore = 0 ),
    ( low_rotatable_bonds(RotBonds) -> RotScore = 1 ; RotScore = 0 ),
    ( has_basic_nitrogen(NumBasicNitrogens) -> NitrogenScore = 1 ; NitrogenScore = 0 ),
    ( optimal_logp_for_cns(LogP) -> LogPScore = 1 ; LogPScore = 0 ),
    LipinskiScore is 1.0 - (LipinskiViolations * 0.25),
    RawConfidence is (LipinskiScore * 0.4) + (TPSAScore * 0.2) +
                     (NitrogenScore * 0.2) + (LogPScore * 0.1) + (RotScore * 0.1),
    Confidence is max(0.0, min(1.0, RawConfidence)).

% ------------------------------------------------------------------------------
% TIERED RECOMMENDATION SYSTEM (Phase 1.3)
% ------------------------------------------------------------------------------

% Calculate overall compound score (0-100)
calculate_compound_score(PIC50, MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, AromaticRings, Score) :-
    % Activity component (0-40 points)
    ActivityPoints is min(40, max(0, (PIC50 - 4.0) * 10)),

    % Drug-likeness component (0-30 points)
    count_lipinski_violations(MW, LogP, HBD, HBA, LipViol),
    count_veber_violations(TPSA, RotBonds, HBD, HBA, VeberViol),
    DrugLikePoints is max(0, 30 - (LipViol * 5) - (VeberViol * 5)),

    % CNS/Safety component (0-15 points)
    calculate_cns_mpo_score(MW, LogP, TPSA, HBD, CNSMPO),
    ( pfizer_3_75_safe(LogP, TPSA) -> SafeBonus = 5 ; SafeBonus = 0 ),
    CNSSafetyPoints is min(15, (CNSMPO * 2) + SafeBonus),

    % Pharmacophore component (0-15 points)
    ( has_basic_nitrogen(NumBasicNitrogens) -> N_Points = 7 ; N_Points = 0 ),
    ( has_aromatic_rings(AromaticRings) -> Ar_Points = 5 ; Ar_Points = 0 ),
    ( optimal_logp_for_cns(LogP) -> LogP_Points = 3 ; LogP_Points = 0 ),
    PharmPoints is N_Points + Ar_Points + LogP_Points,

    Score is ActivityPoints + DrugLikePoints + CNSSafetyPoints + PharmPoints.

% Assign recommendation tier based on score and key criteria
recommendation_tier(Score, PIC50, LipViol, HasPharmacophore, Tier) :-
    (
        Score >= 85, PIC50 >= 7.0, LipViol =< 1, HasPharmacophore = true
    ->
        Tier = 'PRIORITY_CANDIDATE'
    ;
        Score >= 70, PIC50 >= 6.5, LipViol =< 2, HasPharmacophore = true
    ->
        Tier = 'HIGH_PRIORITY'
    ;
        Score >= 55, PIC50 >= 6.0, HasPharmacophore = true
    ->
        Tier = 'INVESTIGATE'
    ;
        Score >= 40, HasPharmacophore = true
    ->
        Tier = 'OPTIMIZE'
    ;
        PIC50 < 5.0
    ->
        Tier = 'DEPRIORITIZE_INACTIVE'
    ;
        HasPharmacophore = false
    ->
        Tier = 'DEPRIORITIZE_NO_PHARMACOPHORE'
    ;
        Tier = 'REJECT'
    ).

% Final recommendation combining activity prediction and drug-likeness
% Returns: 'highly_recommended', 'recommended', 'requires_optimization', 'not_recommended'
final_recommendation(PredictedActivity, MW, LogP, HBD, HBA, TPSA, RotBonds,
                     NumBasicNitrogens, AromaticRings, Recommendation, Confidence, Reasons) :-
    % Classify activity
    activity_class(PredictedActivity, ActivityClass),

    % Count Lipinski violations
    count_lipinski_violations(MW, LogP, HBD, HBA, LipinskiViolations),

    % Check key properties
    ( tpsa_bbb_permeable(TPSA) -> TPSAPass = true ; TPSAPass = false ),
    ( has_basic_nitrogen(NumBasicNitrogens) -> NitrogenPass = true ; NitrogenPass = false ),
    ( has_aromatic_rings(AromaticRings) -> AromaticPass = true ; AromaticPass = false ),
    ( optimal_logp_for_cns(LogP) -> _LogPPass = true ; _LogPPass = false ),

    % Calculate confidence
    calculate_confidence(MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, Confidence),

    % Determine recommendation
    (
        % HIGHLY RECOMMENDED: Active + excellent drug-like properties
        (ActivityClass = 'highly_active' ; ActivityClass = 'active'),
        LipinskiViolations =< 1,
        TPSAPass = true,
        NitrogenPass = true,
        AromaticPass = true
    ->
        Recommendation = 'HIGHLY RECOMMENDED: Excellent TAAR1 drug candidate',
        Reasons = 'High activity, optimal drug-like properties, TAAR1 pharmacophore present'
    ;
        % RECOMMENDED: Active but some property issues OR highly active with property issues
        (ActivityClass = 'highly_active' ; ActivityClass = 'active'),
        NitrogenPass = true,
        AromaticPass = true
    ->
        Recommendation = 'RECOMMENDED: Promising candidate with minor concerns',
        ( LipinskiViolations > 1 ->
            Reasons = 'Active but has Lipinski violations - may need optimization'
        ; TPSAPass = false ->
            Reasons = 'Active but TPSA suboptimal for CNS - consider derivatives'
        ;
            Reasons = 'Active with TAAR1 pharmacophore but some ADMET concerns'
        )
    ;
        % REQUIRES OPTIMIZATION: Moderate activity or missing key features
        (ActivityClass = 'moderately_active' ; ActivityClass = 'weakly_active'),
        NitrogenPass = true,
        AromaticPass = true
    ->
        Recommendation = 'REQUIRES OPTIMIZATION: Moderate activity',
        Reasons = 'Has TAAR1 pharmacophore but needs potency improvement'
    ;
        % NOT RECOMMENDED: Inactive or missing pharmacophore
        ActivityClass = 'inactive'
    ->
        Recommendation = 'NOT RECOMMENDED: Inactive compound',
        Reasons = 'Predicted activity too low for TAAR1 target'
    ;
        NitrogenPass = false
    ->
        Recommendation = 'NOT RECOMMENDED: Missing basic nitrogen',
        Reasons = 'Lacks essential TAAR1 pharmacophore element (basic nitrogen)'
    ;
        AromaticPass = false
    ->
        Recommendation = 'NOT RECOMMENDED: Missing aromatic system',
        Reasons = 'Lacks essential TAAR1 pharmacophore element (aromatic ring)'
    ;
        % FALLBACK: Some other issue
        Recommendation = 'REQUIRES FURTHER ANALYSIS',
        Reasons = 'Does not clearly fit standard criteria'
    ).

% ------------------------------------------------------------------------------
% 11. DETAILED ANALYSIS QUERY
% ------------------------------------------------------------------------------
% Comprehensive analysis for reporting (ENHANCED with new rules)

detailed_analysis(PredictedActivity, MW, LogP, HBD, HBA, TPSA, RotBonds,
                  NumBasicNitrogens, AromaticRings, Analysis) :-
    % Activity classification
    activity_class(PredictedActivity, ActivityClass),

    % Lipinski analysis
    count_lipinski_violations(MW, LogP, HBD, HBA, LipinskiViolations),

    % Veber analysis (NEW)
    count_veber_violations(TPSA, RotBonds, HBD, HBA, VeberViolations),
    ( veber_compliant(TPSA, RotBonds, HBD, HBA) -> VeberStatus = 'PASS' ; VeberStatus = 'FAIL' ),

    % CNS MPO analysis (NEW)
    calculate_cns_mpo_score(MW, LogP, TPSA, HBD, CNSMPOScore),
    cns_mpo_class(CNSMPOScore, CNSMPOClass),

    % Lead-likeness analysis (NEW)
    count_lead_violations(MW, LogP, HBD, HBA, RotBonds, LeadViolations),
    ( lead_like(MW, LogP, HBD, HBA, RotBonds) -> LeadStatus = 'PASS' ; LeadStatus = 'FAIL' ),

    % Safety checks (NEW)
    ( pfizer_3_75_safe(LogP, TPSA) -> PfizerSafe = 'PASS' ; PfizerSafe = 'RISK' ),
    ( gsk_4_400_compliant(MW, LogP) -> GSKStatus = 'PASS' ; GSKStatus = 'FAIL' ),

    % ADMET checks
    ( tpsa_oral_bioavailable(TPSA) -> OralBioavail = 'PASS' ; OralBioavail = 'FAIL' ),
    ( tpsa_bbb_permeable(TPSA) -> BBBPermeable = 'PASS' ; BBBPermeable = 'FAIL' ),
    ( low_rotatable_bonds(RotBonds) -> FlexibilityCheck = 'PASS' ; FlexibilityCheck = 'FAIL' ),

    % Pharmacophore checks
    ( has_basic_nitrogen(NumBasicNitrogens) -> NitrogenCheck = 'PASS' ; NitrogenCheck = 'FAIL' ),
    ( has_aromatic_rings(AromaticRings) -> AromaticCheck = 'PASS' ; AromaticCheck = 'FAIL' ),
    ( optimal_logp_for_cns(LogP) -> LogPCheck = 'PASS' ; LogPCheck = 'FAIL' ),

    % Final recommendation
    final_recommendation(PredictedActivity, MW, LogP, HBD, HBA, TPSA, RotBonds,
                        NumBasicNitrogens, AromaticRings, Recommendation, Confidence, Reasons),

    % Compile ENHANCED analysis structure
    Analysis = analysis(
        predicted_activity(PredictedActivity, ActivityClass),
        lipinski(violations(LipinskiViolations), mw(MW), logp(LogP), hbd(HBD), hba(HBA)),
        veber(violations(VeberViolations), status(VeberStatus), tpsa(TPSA), rotbonds(RotBonds)),
        cns_mpo(score(CNSMPOScore), class(CNSMPOClass)),
        lead_likeness(violations(LeadViolations), status(LeadStatus)),
        safety(pfizer_3_75(PfizerSafe), gsk_4_400(GSKStatus)),
        admet(tpsa(TPSA, OralBioavail, BBBPermeable), flexibility(RotBonds, FlexibilityCheck)),
        pharmacophore(nitrogen(NumBasicNitrogens, NitrogenCheck),
                     aromatic(AromaticRings, AromaticCheck),
                     logp(LogP, LogPCheck)),
        recommendation(Recommendation, Confidence, Reasons)
    ).

% ------------------------------------------------------------------------------
% 12. HELPER PREDICATES FOR PYTHON INTEGRATION
% ------------------------------------------------------------------------------

% Query to get recommendation only
get_recommendation(PredictedActivity, MW, LogP, HBD, HBA, TPSA, RotBonds,
                   NumBasicNitrogens, AromaticRings, Recommendation) :-
    final_recommendation(PredictedActivity, MW, LogP, HBD, HBA, TPSA, RotBonds,
                        NumBasicNitrogens, AromaticRings, Recommendation, _, _).

% Query to get confidence only
get_confidence(MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, Confidence) :-
    calculate_confidence(MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, Confidence).

% Query to check if compound is drug-like
is_drug_like(MW, LogP, HBD, HBA, TPSA, RotBonds) :-
    drug_like(MW, LogP, HBD, HBA, TPSA, RotBonds).

% Query to check if compound is CNS drug-like
is_cns_drug_like(MW, LogP, HBD, HBA, TPSA, RotBonds) :-
    cns_drug_like(MW, LogP, HBD, HBA, TPSA, RotBonds).

% Query to check if compound satisfies TAAR1 pharmacophore
is_taar1_pharmacophore(NumBasicNitrogens, AromaticRings) :-
    has_basic_nitrogen(NumBasicNitrogens),
    has_aromatic_rings(AromaticRings).

% ------------------------------------------------------------------------------
% 13. NEW HELPER PREDICATES (Phase 1.1 Enhancements)
% ------------------------------------------------------------------------------

% Veber compliance check
is_veber_compliant(TPSA, RotBonds, HBD, HBA) :-
    veber_compliant(TPSA, RotBonds, HBD, HBA).

get_veber_violations(TPSA, RotBonds, HBD, HBA, Violations) :-
    count_veber_violations(TPSA, RotBonds, HBD, HBA, Violations).

% CNS MPO queries
get_cns_mpo_score(MW, LogP, TPSA, HBD, Score) :-
    calculate_cns_mpo_score(MW, LogP, TPSA, HBD, Score).

get_cns_mpo_class(MW, LogP, TPSA, HBD, Class) :-
    calculate_cns_mpo_score(MW, LogP, TPSA, HBD, Score),
    cns_mpo_class(Score, Class).

is_cns_mpo_compliant(MW, LogP, TPSA, HBD) :-
    cns_mpo_compliant(MW, LogP, TPSA, HBD).

% Lead-likeness queries
is_lead_like(MW, LogP, HBD, HBA, RotBonds) :-
    lead_like(MW, LogP, HBD, HBA, RotBonds).

get_lead_violations(MW, LogP, HBD, HBA, RotBonds, Violations) :-
    count_lead_violations(MW, LogP, HBD, HBA, RotBonds, Violations).

% Safety rule queries
is_pfizer_3_75_safe(LogP, TPSA) :-
    pfizer_3_75_safe(LogP, TPSA).

has_pfizer_3_75_risk(LogP, TPSA) :-
    pfizer_3_75_risk(LogP, TPSA).

is_gsk_4_400_compliant(MW, LogP) :-
    gsk_4_400_compliant(MW, LogP).

% Comprehensive drug-likeness summary
% Returns counts of all rule violations for Python processing
get_all_violations(MW, LogP, HBD, HBA, TPSA, RotBonds, LipViol, VeberViol, LeadViol) :-
    count_lipinski_violations(MW, LogP, HBD, HBA, LipViol),
    count_veber_violations(TPSA, RotBonds, HBD, HBA, VeberViol),
    count_lead_violations(MW, LogP, HBD, HBA, RotBonds, LeadViol).

% Comprehensive compliance check (all rules)
% Returns true if compound passes Lipinski, Veber, and CNS MPO
comprehensive_drug_like(MW, LogP, HBD, HBA, TPSA, RotBonds) :-
    lipinski_compliant(MW, LogP, HBD, HBA),
    veber_compliant(TPSA, RotBonds, HBD, HBA),
    gsk_4_400_compliant(MW, LogP).

% TAAR1-optimized drug candidate check
% For TAAR1 (CNS target), combines pharmacophore + CNS properties
taar1_optimized_candidate(MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, AromaticRings) :-
    taar1_drug_like(MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, AromaticRings),
    pfizer_3_75_safe(LogP, TPSA),
    calculate_cns_mpo_score(MW, LogP, TPSA, HBD, CNSScore),
    CNSScore >= 3.5.

% ------------------------------------------------------------------------------
% 14. ACTIVITY CLASSIFICATION HELPERS (Phase 1.2)
% ------------------------------------------------------------------------------

% Get development stage for a compound
get_development_stage(PIC50, MW, Stage) :-
    development_stage(PIC50, MW, Stage).

% Get TAAR1-specific activity class
get_taar1_activity_class(PIC50, Class) :-
    taar1_activity_class(PIC50, Class).

% Calculate ligand efficiency metrics
get_ligand_efficiency(PIC50, HeavyAtomCount, LE) :-
    calculate_ligand_efficiency(PIC50, HeavyAtomCount, LE).

get_bei(PIC50, MW, BEI) :-
    calculate_bei(PIC50, MW, BEI).

get_lle(PIC50, LogP, LLE) :-
    calculate_lle(PIC50, LogP, LLE).

get_sei(PIC50, PSA, SEI) :-
    calculate_sei(PIC50, PSA, SEI).

% Comprehensive efficiency assessment
ligand_efficiency_assessment(PIC50, MW, LogP, TPSA, HeavyAtomCount, Assessment) :-
    calculate_ligand_efficiency(PIC50, HeavyAtomCount, LE),
    calculate_bei(PIC50, MW, BEI),
    calculate_lle(PIC50, LogP, LLE),
    calculate_sei(PIC50, TPSA, SEI),
    ( good_ligand_efficiency(LE) -> LEStatus = 'good' ; LEStatus = 'poor' ),
    ( good_bei(BEI) -> BEIStatus = 'good' ; BEIStatus = 'poor' ),
    ( good_lle(LLE) -> LLEStatus = 'good' ; LLEStatus = 'poor' ),
    ( good_sei(SEI) -> SEIStatus = 'good' ; SEIStatus = 'poor' ),
    Assessment = efficiency_metrics(
        le(LE, LEStatus),
        bei(BEI, BEIStatus),
        lle(LLE, LLEStatus),
        sei(SEI, SEIStatus)
    ).

% Check if compound meets efficiency thresholds for optimization
is_efficient_ligand(PIC50, MW, LogP, HeavyAtomCount) :-
    calculate_ligand_efficiency(PIC50, HeavyAtomCount, LE),
    calculate_bei(PIC50, MW, BEI),
    calculate_lle(PIC50, LogP, LLE),
    good_ligand_efficiency(LE),
    good_bei(BEI),
    good_lle(LLE).

% Potency queries
is_potent(PIC50) :- is_nanomolar_potent(PIC50).
is_submicromolar(PIC50) :- is_submicromolar_potent(PIC50).
is_micromolar(PIC50) :- is_micromolar_potent(PIC50).

% Activity cliff pair detection helper
detect_activity_cliff(PIC50_1, PIC50_2, Similarity, IsCliff) :-
    ( is_activity_cliff_pair(PIC50_1, PIC50_2, Similarity) ->
        IsCliff = true
    ;
        IsCliff = false
    ).

% ------------------------------------------------------------------------------
% 15. RECOMMENDATION ENGINE HELPERS (Phase 1.3)
% ------------------------------------------------------------------------------

% Get compound score (0-100)
get_compound_score(PIC50, MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, AromaticRings, Score) :-
    calculate_compound_score(PIC50, MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, AromaticRings, Score).

% Get recommendation tier
get_recommendation_tier(PIC50, MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, AromaticRings, Tier) :-
    calculate_compound_score(PIC50, MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, AromaticRings, Score),
    count_lipinski_violations(MW, LogP, HBD, HBA, LipViol),
    ( has_basic_nitrogen(NumBasicNitrogens), has_aromatic_rings(AromaticRings) ->
        HasPharm = true
    ;
        HasPharm = false
    ),
    recommendation_tier(Score, PIC50, LipViol, HasPharm, Tier).

% Get enhanced confidence score
get_enhanced_confidence(MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, PIC50, Confidence) :-
    calculate_confidence_enhanced(MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, PIC50, Confidence).

% Full recommendation assessment returning all details
full_recommendation_assessment(PIC50, MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, AromaticRings, Assessment) :-
    % Calculate compound score
    calculate_compound_score(PIC50, MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, AromaticRings, Score),

    % Get tier
    count_lipinski_violations(MW, LogP, HBD, HBA, LipViol),
    ( has_basic_nitrogen(NumBasicNitrogens), has_aromatic_rings(AromaticRings) ->
        HasPharm = true
    ;
        HasPharm = false
    ),
    recommendation_tier(Score, PIC50, LipViol, HasPharm, Tier),

    % Get confidence
    calculate_confidence_enhanced(MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicNitrogens, PIC50, Confidence),

    % Get activity and TAAR1 class
    activity_class(PIC50, ActivityClass),
    taar1_activity_class(PIC50, TAAR1Class),

    % Get development stage
    development_stage(PIC50, MW, DevStage),

    % Get CNS MPO
    calculate_cns_mpo_score(MW, LogP, TPSA, HBD, CNSMPO),
    cns_mpo_class(CNSMPO, CNSClass),

    % Compile assessment
    Assessment = recommendation_assessment(
        score(Score),
        tier(Tier),
        confidence(Confidence),
        activity(ActivityClass, TAAR1Class),
        development(DevStage),
        cns_mpo(CNSMPO, CNSClass),
        pharmacophore(HasPharm),
        violations(lipinski(LipViol))
    ).

% Tier description helper
tier_description('PRIORITY_CANDIDATE', 'Top-tier drug candidate with excellent properties and high activity').
tier_description('HIGH_PRIORITY', 'Strong candidate worthy of immediate follow-up').
tier_description('INVESTIGATE', 'Promising compound requiring further characterization').
tier_description('OPTIMIZE', 'Potential lead requiring optimization').
tier_description('DEPRIORITIZE_INACTIVE', 'Low predicted activity - deprioritize').
tier_description('DEPRIORITIZE_NO_PHARMACOPHORE', 'Missing TAAR1 pharmacophore elements').
tier_description('REJECT', 'Does not meet minimum criteria').

% ==============================================================================
% 16. EXPLANATION SYSTEM (Phase 1.5)
% ==============================================================================
% Natural language explanation generation for hybrid AI recommendations.
% Provides human-readable justifications for each assessment component.

% ------------------------------------------------------------------------------
% Activity Explanations
% ------------------------------------------------------------------------------

explain_activity(PIC50, Explanation) :-
    ( PIC50 >= 8.0 ->
        Explanation = 'The compound shows EXCEPTIONAL predicted activity (pIC50 >= 8.0), indicating sub-nanomolar potency. This places it among the most potent TAAR1 ligands known.'
    ; PIC50 >= 7.0 ->
        Explanation = 'The compound shows HIGH predicted activity (pIC50 7.0-8.0), indicating nanomolar potency. This is consistent with clinically relevant TAAR1 modulators.'
    ; PIC50 >= 6.0 ->
        Explanation = 'The compound shows MODERATE predicted activity (pIC50 6.0-7.0), similar to endogenous trace amines. Further optimization may improve potency.'
    ; PIC50 >= 5.0 ->
        Explanation = 'The compound shows WEAK predicted activity (pIC50 5.0-6.0). While it may bind TAAR1, therapeutic relevance is limited without optimization.'
    ;
        Explanation = 'The compound shows POOR predicted activity (pIC50 < 5.0). It is unlikely to have significant TAAR1 modulation at relevant concentrations.'
    ).

explain_activity_comparison(PIC50, Explanation) :-
    ( PIC50 > 7.5 ->
        Explanation = 'This compound is predicted to be significantly MORE POTENT than endogenous trace amines (phenethylamine, tyramine) which typically show pIC50 values around 6.0-6.5.'
    ; PIC50 > 6.5 ->
        Explanation = 'This compound is predicted to have SIMILAR or slightly better potency compared to endogenous trace amines.'
    ;
        Explanation = 'This compound is predicted to be LESS POTENT than endogenous trace amines, which may limit its therapeutic utility.'
    ).

% ------------------------------------------------------------------------------
% Drug-likeness Explanations
% ------------------------------------------------------------------------------

explain_lipinski(MW, LogP, HBD, HBA, Explanation) :-
    count_lipinski_violations(MW, LogP, HBD, HBA, Violations),
    ( Violations = 0 ->
        Explanation = 'The compound FULLY COMPLIES with Lipinski\'s Rule of Five, predicting good oral bioavailability. All parameters (MW, LogP, HBD, HBA) are within optimal ranges.'
    ; Violations = 1 ->
        Explanation = 'The compound has ONE Lipinski violation, which is generally acceptable. Many successful drugs have one violation while maintaining good oral absorption.'
    ; Violations = 2 ->
        Explanation = 'The compound has TWO Lipinski violations, suggesting potential oral bioavailability issues. Consider structural modifications to improve drug-likeness.'
    ;
        Explanation = 'The compound has MULTIPLE Lipinski violations (3+), strongly suggesting poor oral bioavailability. Alternative delivery routes or significant structural changes may be needed.'
    ).

explain_veber(TPSA, RotBonds, HBD, HBA, Explanation) :-
    count_veber_violations(TPSA, RotBonds, HBD, HBA, Violations),
    ( Violations = 0 ->
        Explanation = 'The compound PASSES Veber rules: moderate polarity (TPSA) and limited rotatable bonds predict good membrane permeability and oral absorption.'
    ;
        Explanation = 'The compound FAILS one or more Veber rules, suggesting potential issues with intestinal absorption due to excessive polarity or molecular flexibility.'
    ).

explain_cns_mpo(Score, Explanation) :-
    ( Score >= 4.0 ->
        Explanation = 'EXCELLENT CNS MPO score (4+/5). The compound has optimal physicochemical properties for blood-brain barrier penetration, crucial for TAAR1 CNS targets.'
    ; Score >= 3.0 ->
        Explanation = 'GOOD CNS MPO score (3-4/5). Reasonable CNS penetration expected, though some properties could be optimized.'
    ; Score >= 2.0 ->
        Explanation = 'MODERATE CNS MPO score (2-3/5). CNS penetration may be limited. Consider reducing TPSA or molecular weight.'
    ;
        Explanation = 'POOR CNS MPO score (<2/5). Significant barriers to CNS penetration predicted. For TAAR1 CNS targets, substantial optimization needed.'
    ).

% ------------------------------------------------------------------------------
% Pharmacophore Explanations
% ------------------------------------------------------------------------------

explain_pharmacophore(NumBasicN, AromaticRings, Explanation) :-
    ( NumBasicN >= 1, AromaticRings >= 1 ->
        Explanation = 'The compound contains the ESSENTIAL TAAR1 PHARMACOPHORE: a basic nitrogen (protonatable amine) positioned near an aromatic ring system. This mimics endogenous trace amines and is required for TAAR1 receptor binding.'
    ; NumBasicN >= 1, AromaticRings = 0 ->
        Explanation = 'The compound has a basic nitrogen but LACKS an aromatic ring system. While it may interact with aminergic receptors, the absence of the aromatic component suggests reduced TAAR1 affinity.'
    ; NumBasicN = 0, AromaticRings >= 1 ->
        Explanation = 'The compound LACKS a basic nitrogen despite having aromatic features. The basic nitrogen is CRITICAL for TAAR1 binding as it forms key ionic interactions with the receptor.'
    ;
        Explanation = 'The compound LACKS BOTH key pharmacophore elements (basic nitrogen AND aromatic ring). It is UNLIKELY to be a TAAR1 ligand.'
    ).

% ------------------------------------------------------------------------------
% Safety Explanations
% ------------------------------------------------------------------------------

explain_safety(LogP, TPSA, MW, Explanation) :-
    % Pfizer 3/75 assessment
    ( LogP > 3, TPSA < 75 ->
        Safety1 = 'CAUTION: Pfizer 3/75 rule flagged - high lipophilicity (LogP>3) with low polarity (TPSA<75) associated with increased toxicity risk. '
    ;
        Safety1 = 'Pfizer 3/75 safety rule PASSED. '
    ),
    % GSK 4/400 assessment - need to handle both conditions explicitly
    ( LogP > 4 ->
        Safety2 = 'GSK 4/400 rule flagged (LogP>4) - consider optimizing lipophilicity.'
    ; MW > 400 ->
        Safety2 = 'GSK 4/400 rule flagged (MW>400) - consider reducing molecular weight.'
    ;
        Safety2 = 'GSK 4/400 safety parameters are acceptable.'
    ),
    atom_concat(Safety1, Safety2, Explanation).

% ------------------------------------------------------------------------------
% Efficiency Explanations
% ------------------------------------------------------------------------------

explain_efficiency(LE, BEI, LLE, Explanation) :-
    ( LE >= 0.3, BEI >= 14, LLE >= 5 ->
        Explanation = 'EXCELLENT ligand efficiency metrics across all measures. The compound achieves high potency relative to its size and lipophilicity, suggesting a well-optimized binding interaction.'
    ; LE >= 0.3 ->
        Explanation = 'Good ligand efficiency (LE >= 0.3) indicates efficient binding per heavy atom. Some efficiency metrics could be improved through optimization.'
    ;
        Explanation = 'Ligand efficiency metrics are BELOW OPTIMAL. Consider whether the compound\'s potency justifies its molecular size and lipophilicity.'
    ).

% ------------------------------------------------------------------------------
% Tier Explanations
% ------------------------------------------------------------------------------

explain_tier('PRIORITY_CANDIDATE', Explanation) :-
    Explanation = 'PRIORITY CANDIDATE: This compound represents an EXCEPTIONAL drug candidate. It combines high predicted activity (pIC50 >= 7.0), excellent drug-likeness, and the complete TAAR1 pharmacophore. Immediate advancement to lead optimization is recommended.'.

explain_tier('HIGH_PRIORITY', Explanation) :-
    Explanation = 'HIGH PRIORITY: A STRONG drug candidate with good activity and acceptable properties. Minor optimization may enhance specific parameters, but the compound is suitable for further development.'.

explain_tier('INVESTIGATE', Explanation) :-
    Explanation = 'INVESTIGATE: A PROMISING compound warranting further study. While not yet optimized, it shows sufficient activity and appropriate structural features to merit additional characterization and testing.'.

explain_tier('OPTIMIZE', Explanation) :-
    Explanation = 'OPTIMIZE: This compound has POTENTIAL but requires significant optimization. The TAAR1 pharmacophore is present, but potency and/or drug-like properties need improvement before advancement.'.

explain_tier('DEPRIORITIZE_INACTIVE', Explanation) :-
    Explanation = 'DEPRIORITIZE (Low Activity): The predicted activity is too low for therapeutic relevance. While the compound may have other uses, it is unlikely to be effective as a TAAR1 modulator.'.

explain_tier('DEPRIORITIZE_NO_PHARMACOPHORE', Explanation) :-
    Explanation = 'DEPRIORITIZE (No Pharmacophore): The compound lacks essential TAAR1 pharmacophore elements. Without the basic nitrogen-aromatic system, TAAR1 binding is not expected.'.

explain_tier('REJECT', Explanation) :-
    Explanation = 'REJECT: The compound fails to meet minimum criteria for a TAAR1 drug candidate due to multiple issues. Consider alternative scaffolds.'.

explain_tier(_, Explanation) :-
    Explanation = 'Unable to generate explanation for unknown tier.'.

% ------------------------------------------------------------------------------
% Full Explanation Generation
% ------------------------------------------------------------------------------

% Generate complete explanation for a compound assessment
generate_full_explanation(PIC50, MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicN, AromaticRings, FullExplanation) :-
    % Get all component explanations
    explain_activity(PIC50, ActivityExp),
    explain_activity_comparison(PIC50, ComparisonExp),
    explain_lipinski(MW, LogP, HBD, HBA, LipinskiExp),
    explain_veber(TPSA, RotBonds, HBD, HBA, VeberExp),
    calculate_cns_mpo_score(MW, LogP, TPSA, HBD, CNSScore),
    explain_cns_mpo(CNSScore, CNSExp),
    explain_pharmacophore(NumBasicN, AromaticRings, PharmExp),
    explain_safety(LogP, TPSA, MW, SafetyExp),

    % Get tier explanation
    get_recommendation_tier(PIC50, MW, LogP, HBD, HBA, TPSA, RotBonds, NumBasicN, AromaticRings, Tier),
    explain_tier(Tier, TierExp),

    % Combine into structured explanation
    FullExplanation = explanation(
        activity(ActivityExp, ComparisonExp),
        drug_likeness(LipinskiExp, VeberExp, CNSExp),
        pharmacophore(PharmExp),
        safety(SafetyExp),
        recommendation(TierExp)
    ).

% Query interface for Python
get_activity_explanation(PIC50, Explanation) :-
    explain_activity(PIC50, Explanation).

get_comparison_explanation(PIC50, Explanation) :-
    explain_activity_comparison(PIC50, Explanation).

get_lipinski_explanation(MW, LogP, HBD, HBA, Explanation) :-
    explain_lipinski(MW, LogP, HBD, HBA, Explanation).

get_veber_explanation(TPSA, RotBonds, HBD, HBA, Explanation) :-
    explain_veber(TPSA, RotBonds, HBD, HBA, Explanation).

get_cns_explanation(MW, LogP, TPSA, HBD, Explanation) :-
    calculate_cns_mpo_score(MW, LogP, TPSA, HBD, Score),
    explain_cns_mpo(Score, Explanation).

get_pharmacophore_explanation(NumBasicN, AromaticRings, Explanation) :-
    explain_pharmacophore(NumBasicN, AromaticRings, Explanation).

get_safety_explanation(LogP, TPSA, MW, Explanation) :-
    explain_safety(LogP, TPSA, MW, Explanation).

get_tier_explanation(Tier, Explanation) :-
    explain_tier(Tier, Explanation).

% ==============================================================================
% END OF KNOWLEDGE BASE
% ==============================================================================
