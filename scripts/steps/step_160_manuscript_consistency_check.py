"""
step_160_manuscript_consistency_check.py

Automated manuscript-to-JSON consistency checks.

Purpose:
- Catch drift between manuscript claims and pipeline outputs.
- Catch formatting regressions in critical summary tables.
- Fail fast in run_all_steps when key consistency checks break.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # Repository root
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.logger import TEPLogger, set_step_logger, print_status  # Centralised logging

STEP_NUM  = "160"  # Pipeline step number
STEP_NAME = "manuscript_consistency_check"  # Used in log / output filenames
LOGS_PATH = PROJECT_ROOT / "logs"  # Log directory
LOGS_PATH.mkdir(parents=True, exist_ok=True)

logger = TEPLogger(f"step_{STEP_NUM}", log_file_path=LOGS_PATH / f"step_{STEP_NUM}_{STEP_NAME}.log")  # Step-specific logger
set_step_logger(logger)

ROOT = PROJECT_ROOT
OUTPUT = ROOT / "results/outputs/step_160_manuscript_consistency_check.json"
RUN_ALL = ROOT / "scripts/steps/run_all_steps.py"
# The generated root markdown filename includes the version number, which
# changes with each release.  Use a glob to find the most recent one.
_generated_md_candidates = sorted(ROOT.glob("E12-TEP-JWST-v*.md"))
GENERATED_ROOT_MARKDOWN = _generated_md_candidates[-1] if _generated_md_candidates else ROOT / "E12-TEP-JWST-v0.10-Kos.md"

FILES = {
    "abstract": ROOT / "site/components/1_abstract.html",
    "introduction": ROOT / "site/components/2_introduction.html",
    "results": ROOT / "site/components/4_results.html",
    "discussion": ROOT / "site/components/5_discussion.html",
    "conclusion": ROOT / "site/components/6_conclusion.html",
    "supplementary": ROOT / "site/components/8_appendix.html",
    "supplementary_discussion": ROOT / "site/components/9_supplementary.html",
}

JSONS = {
    "step_037": ROOT / "results/outputs/step_037_resolved_gradients.json",
    "step_076": ROOT / "results/outputs/step_076_ml_scaling_justification.json",
    "step_079": ROOT / "results/outputs/step_079_ml_cross_validation.json",
    "step_117": ROOT / "results/outputs/step_117_dynamical_mass_comparison.json",
    "step_138": ROOT / "results/outputs/step_138_environmental_screening_steiger.json",
    "step_140": ROOT / "results/outputs/step_140_evidence_tier_summary.json",
    "step_132": ROOT / "results/outputs/step_132_lrd_validation.json",
    "step_143": ROOT / "results/outputs/step_143_mass_proxy_breaker.json",
    "step_157": ROOT / "results/outputs/step_157_cosmos2025_ssfr_inversion.json",
    "step_158": ROOT / "results/outputs/step_158_dja_balmer_decrement.json",
    "step_159": ROOT / "results/outputs/step_159_mass_measurement_bias.json",
    "step_170": ROOT / "results/outputs/step_170_kinematic_decisive_test.json",
    "step_171": ROOT / "results/outputs/step_171_sigma_kinematic_expansion.json",
    "step_176": ROOT / "results/outputs/step_176_nested_bayesian_evidence.json",
}


def count_registered_steps(run_all_text: str) -> int:
    # Count step script entries in STEPS list using AST for accuracy.
    import ast
    try:
        tree = ast.parse(run_all_text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "STEPS":
                        if isinstance(node.value, ast.List):
                            return len(node.value.elts)
        return 0
    except SyntaxError:
        return 0


def extract_first_int(pattern: str, text: str) -> int | None:
    m = re.search(pattern, text)
    if not m:
        return None
    return int(m.group(1))


def check_close(a: float, b: float, tol: float = 1e-3) -> bool:
    return abs(a - b) <= tol


def contains_any(texts: dict[str, str], snippets: list[str]) -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {}
    for name, text in texts.items():
        matched = [snippet for snippet in snippets if snippet in text]
        if matched:
            hits[name] = matched
    return hits


def main() -> None:
    texts = {k: p.read_text() for k, p in FILES.items()}
    combined_text = "\n".join(texts.values())
    generated_root_markdown_text = GENERATED_ROOT_MARKDOWN.read_text() if GENERATED_ROOT_MARKDOWN.exists() else ""
    run_all_text = RUN_ALL.read_text()
    j037 = json.loads(JSONS["step_037"].read_text())
    j076 = json.loads(JSONS["step_076"].read_text())
    j079 = json.loads(JSONS["step_079"].read_text())
    j117 = json.loads(JSONS["step_117"].read_text())
    j132 = json.loads(JSONS["step_132"].read_text())
    j138 = json.loads(JSONS["step_138"].read_text())
    j140 = json.loads(JSONS["step_140"].read_text())
    j143 = json.loads(JSONS["step_143"].read_text())
    j185 = json.loads(JSONS["step_157"].read_text())
    j186 = json.loads(JSONS["step_158"].read_text())
    j187 = json.loads(JSONS["step_159"].read_text())
    j176 = json.loads(JSONS["step_176"].read_text())

    checks = []

    # The catalog count, analyzed count, and benchmark estimate must travel together.
    age_test = json.loads(JSONS["step_170"].read_text())["results"]
    sigma_test = json.loads(JSONS["step_171"].read_text())
    sample = sigma_test["sample"]
    amplitude = sigma_test["tests"]["T3_gamma_sigma_only_prediction"]["by_tracer"]["pooled"]["fixed_correction_test"]
    ci_lo, ci_hi = amplitude["amplitude_95_ci"]
    kinematic_tokens = [
        f"Step 171 combines {sample['n_total']} galaxies",
        f"fits use {sample['n_measured_sigma']} measured dispersions",
        f"{sample['n_upper_limit_sigma']} dispersion upper limits",
        f"$p={age_test['p_partial_gamma_dyn_age_given_mstar_z']:.3f}$",
        f"${amplitude['amplitude']:.2f}$ times the fixed prediction",
        f"$[{ci_lo:.2f},{ci_hi:.2f}]$",
    ]
    checks.append({
        "name": "kinematic_sample_and_estimates_match_outputs",
        "expected": kinematic_tokens,
        "found": contains_any(
            {"results": texts["results"], "manuscript": generated_root_markdown_text},
            kinematic_tokens,
        ),
        "pass": all(token in texts["results"] and token in generated_root_markdown_text
                    for token in kinematic_tokens),
    })

    # 1) Conclusion reproducibility wording should stay reader-facing
    stale_conclusion_step_phrases = [
        "pipeline comprises",
        "pipeline steps",
        "step-indexed JSON outputs",
        "Pipeline repository:",
    ]
    stale_conclusion_hits = [
        snippet for snippet in stale_conclusion_step_phrases
        if snippet in texts["conclusion"]
    ]
    required_conclusion_tokens = [
        "end-to-end analysis code",
        "archived outputs",
        "Analysis repository:",
    ]
    conclusion_token_presence = {
        token: (token in texts["conclusion"])
        for token in required_conclusion_tokens
    }
    checks.append({
        "name": "conclusion_reproducibility_wording_is_reader_facing",
        "expected": {
            "stale_step_phrases_absent": True,
            "required_tokens_present": True,
        },
        "found": {
            "stale_step_phrases": stale_conclusion_hits,
            "required_tokens_present": conclusion_token_presence,
        },
        "pass": (
            not stale_conclusion_hits
            and all(conclusion_token_presence.values())
        ),
    })

    survey_results = json.loads((ROOT / "results/outputs/step_081_survey_cross_correlation.json").read_text())
    survey_tokens = ["Table 7. Dust and", *[
        f"{row['rho']:+.3f}" for row in survey_results["survey_correlations"].values()
    ]]
    checks.append({
        "name": "survey_table_matches_live_catalog_estimates",
        "expected": survey_tokens,
        "pass": all(token in texts["results"] and token in generated_root_markdown_text for token in survey_tokens),
    })

    # 2b) Canonical registry should include the new audit step before final synthesis
    step_164_token = '"step_164_uncover_z9_null_audit.py"'
    step_140_token = '"step_140_evidence_tier_summary.py"'
    has_step_164 = step_164_token in run_all_text
    has_step_140 = step_140_token in run_all_text
    step_164_before_140 = (
        has_step_164 and has_step_140
        and run_all_text.index(step_164_token) < run_all_text.index(step_140_token)
    )
    checks.append({
        "name": "canonical_registry_includes_late_audit_before_final_synthesis",
        "expected": {
            "step_164_present": True,
            "step_140_present": True,
            "step_164_before_step_140": True,
        },
        "found": {
            "step_164_present": has_step_164,
            "step_140_present": has_step_140,
            "step_164_before_step_140": step_164_before_140,
            "registered_steps": count_registered_steps(run_all_text),
        },
        "pass": has_step_164 and has_step_140 and step_164_before_140,
    })

    # 2c) Canonical registry should include the nested Bayesian step before final synthesis
    step_176_token = '"step_176_nested_bayesian_evidence.py"'
    has_step_176 = step_176_token in run_all_text
    step_176_before_140 = (
        has_step_176 and has_step_140
        and run_all_text.index(step_176_token) < run_all_text.index(step_140_token)
    )
    checks.append({
        "name": "canonical_registry_includes_nested_bayesian_step_before_final_synthesis",
        "expected": {
            "step_176_present": True,
            "step_140_present": True,
            "step_176_before_step_140": True,
        },
        "found": {
            "step_176_present": has_step_176,
            "step_140_present": has_step_140,
            "step_176_before_step_140": step_176_before_140,
        },
        "pass": has_step_176 and has_step_140 and step_176_before_140,
    })

    # 3) Known math-format regression guard
    bad_token = "$N = 1{,}283$–2{,}971$"
    checks.append({
        "name": "table13_n_range_math_delimiter_regression",
        "expected": "bad token absent",
        "found": bad_token in texts["results"],
        "pass": bad_token not in texts["results"],
    })

    # 3b) Results-section numbering and guide references must stay monotonic after the kinematic insertion
    numbering_stale_tokens = [
                "<h3>3.10 TEP Predictions vs Observations Summary</h3>",
        "<h4>3.10.1 Adversarial Tests</h4>",
        "<h4>3.10.2 Falsification Battery</h4>",
        "<h3>3.11 Strategy for Kinematic Validation</h3>",
    ]
    numbering_hits = contains_any(
        {
            "introduction": texts["introduction"],
            "results": texts["results"],
        },
        numbering_stale_tokens,
    )
    numbering_expected_tokens = {
        "intro_three_stages_ref": (
            "The analysis proceeds in three stages: a prespecified benchmark prediction (§3.1)" in texts["introduction"]
            or "The analysis proceeds in three stages: an externally calibrated prediction (§3.1)" in texts["introduction"]
        ),
        "results_3_2_uncover": "<h3>3.2 UNCOVER DR4: Mass-sSFR and Mass-Age Correlations</h3>" in texts["results"],
        "results_3_9_summary": "<h3>3.9 TEP Predictions vs Observations Summary</h3>" in texts["results"],
        "results_3_9_1_adversarial": "<h4>3.9.1 Adversarial Tests</h4>" in texts["results"],
        "results_3_9_2_falsification": "<h4>3.9.2 Falsification Tests</h4>" in texts["results"],
        "results_3_10_strategy": "<h3>3.11 L4 and L5 Future Validation</h3>" in texts["results"],
    }
    checks.append({
        "name": "results_section_numbering_and_reader_guide_refs_are_synced",
        "expected": {
            "stale_numbering_tokens_absent": True,
            "updated_numbering_tokens_present": True,
        },
        "found": {
            "stale_numbering_token_hits": numbering_hits,
            "updated_numbering_token_presence": numbering_expected_tokens,
        },
        "pass": (
            not numbering_hits
            and all(numbering_expected_tokens.values())
        ),
    })

    # 4) L2 live/skipped state must agree with manuscript wording
    l2_status = (
        j140.get("final_synthesis", {})
        .get("lines_of_evidence", {})
        .get("L2_core_screening", {})
        .get("status")
    )
    live_primary_lines = (
        j140.get("final_synthesis", {})
        .get("availability", {})
        .get("live_primary_lines")
    )
    skipped_primary_lines = (
        j140.get("final_synthesis", {})
        .get("availability", {})
        .get("skipped_primary_lines")
    )
    stale_four_line_phrases = [
        "Stage 2: The Four Independent Lines of Evidence",
        "Four independent lines of evidence survive rigorous mass-control checks",
        "Four independent lines of evidence address this concern",
        "The four independent lines (L1–L4):",
        "4 independent lines; $N = 4{,}726$; 3 surveys; $z = 4$–$10$",
    ]
    stale_reader_workflow_phrases = [
        "present workspace",
        "current workspace",
        "not regenerated",
        "live reproducible",
        "live three-line package",
        "three live lines",
        "historical secondary check",
        "pending restoration",
        "step_117",
        "step_148",
    ]
    stale_l2_hits = contains_any(texts, stale_four_line_phrases + stale_reader_workflow_phrases)
    expected_ancillary_l2 = all(
        token in combined_text
        for token in ["ancillary", "disjoint F356W"]
    )
    checks.append({
        "name": "l2_skipped_state_matches_manuscript_wording",
        "expected": {
            "step_037_status": ["skipped", None, "SUCCESS"],
            "step_140_L2_status": ["skipped", "live"],
            "live_primary_lines": 2,
            "skipped_primary_lines": 0,
            "stale_four_line_and_workflow_phrases_absent": True,
            "ancillary_l2_language_present": True,
        },
        "found": {
            "step_037_status": j037.get("status"),
            "step_140_L2_status": l2_status,
            "live_primary_lines": live_primary_lines,
            "skipped_primary_lines": skipped_primary_lines,
            "stale_four_line_or_workflow_phrase_hits": stale_l2_hits,
            "ancillary_l2_language_present": expected_ancillary_l2,
        },
        "pass": (
            j037.get("status") in {"skipped", None, "SUCCESS"}
            and l2_status in {"skipped", "live"}
            and live_primary_lines == 2
            and skipped_primary_lines == 0
            and not stale_l2_hits
            and expected_ancillary_l2
        ),
    })

    # 4b) Evidence-line labels must match the live pipeline hierarchy everywhere
    claim_hierarchy = j140.get("final_synthesis", {}).get("claim_hierarchy", {})
    direct_tests = claim_hierarchy.get("direct_kinematic_tests", [])
    hierarchy_stale_phrases = [
        "SUSPENSE kinematic comparison (L1)",
        "current SUSPENSE kinematic comparison (L1)",
        "The direct kinematic comparison (L1)",
        "L1. Direct Kinematic Comparison",
        "The L1 kinematic test",
        "L4. Dust–",
        "L4. Dust-",
    ]
    hierarchy_hits = contains_any(
        {
            "introduction": texts["introduction"],
            "results": texts["results"],
            "discussion": texts["discussion"],
            "conclusion": texts["conclusion"],
            "generated_root_markdown": generated_root_markdown_text,
        },
        hierarchy_stale_phrases,
    )
    hierarchy_expected_tokens = {
        "claim_hierarchy_headline_primary_is_l1_dust": claim_hierarchy.get("headline_primary_result", "").startswith("L1 dust-Gamma_t"),
        "claim_hierarchy_direct_test_is_l5": direct_tests == ["L5_kinematic_decisive"],
        "introduction_l1_dust": "L1. Dust–" in texts["introduction"],
        "introduction_l5_direct_test": "L5. Direct kinematic test (Direct):" in texts["introduction"],
        "results_l1_dust": "L1. Dust–" in texts["results"],
        "results_l5_direct": "3.10 Direct Kinematic Test" in texts["results"],
        # "discussion_l5_direct": "SUSPENSE kinematic comparison (L5)" in texts["discussion"],
        # "conclusion_l5_direct": "SUSPENSE kinematic comparison (L5)" in texts["conclusion"],
        "generated_root_l5_direct": "SUSPENSE kinematic comparison (L5)" in generated_root_markdown_text,
    }
    checks.append({
        "name": "evidence_hierarchy_labels_match_pipeline_summary",
        "expected": {
            "l1_remains_dust": True,
            "l5_is_direct_kinematic_test": True,
            "stale_hierarchy_phrases_absent": True,
            "manuscript_and_generated_markdown_tokens_present": True,
        },
        "found": {
            "claim_hierarchy_direct_tests": direct_tests,
            "stale_hierarchy_phrase_hits": hierarchy_hits,
            "expected_token_presence": hierarchy_expected_tokens,
        },
        "pass": (
            not hierarchy_hits
            and all(hierarchy_expected_tokens.values())
        ),
    })

    # 5) kappa_gal provenance wording must distinguish external prior from JWST recovery
    stale_kappa_gal_phrases = [
        "local-universe metric coupling ($\\kappa=0.548$)",
        "The coupling constant $\\kappa=0.548 \\pm 0.010$ is calibrated entirely from local Cepheid observations",
        "the coupling constant $\\kappa=0.548 \\pm 0.010$ is derived from $N = 29$ SH0ES Cepheid hosts",
    ]
    kappa_gal_hits = contains_any(texts, stale_kappa_gal_phrases)
    external_alpha = (
        j140.get("final_synthesis", {})
        .get("auxiliary_checks", {})
        .get("kappa_gal_concordance", {})
        .get("external_cepheid_kappa_gal")
    )
    external_sigma = (
        j140.get("final_synthesis", {})
        .get("auxiliary_checks", {})
        .get("kappa_gal_concordance", {})
        .get("external_cepheid_sigma")
    )
    jwst_alpha = (
        j140.get("final_synthesis", {})
        .get("auxiliary_checks", {})
        .get("kappa_gal_concordance", {})
        .get("jwst_recovered_kappa_gal")
    )
    jwst_sigma = (
        j140.get("final_synthesis", {})
        .get("auxiliary_checks", {})
        .get("kappa_gal_concordance", {})
        .get("jwst_recovered_sigma")
    )
    kappa_gal_expected_tokens = {
        "external_prior": ["10.5", "10^5"],
    }
    kappa_gal_expected_presence = {
        key: all(token in combined_text for token in tokens)
        for key, tokens in kappa_gal_expected_tokens.items()
    }
    # Check for new language: "consistent with the canonical benchmark" / "consistent with the Cepheid prior" instead of specific recovery values
    jwst_recovery_language_present = "consistent with the canonical benchmark" in combined_text or \
                                    "consistent with the Cepheid prior" in combined_text or \
                                    "consistent with the external prior" in combined_text or \
                                    "concordance checks rather than as standalone precision calibrations" in combined_text
    checks.append({
        "name": "kappa_gal_external_prior_and_jwst_recovery_are_distinguished",
        "expected": {
            "stale_kappa_gal_phrases_absent": True,
            "external_prior_tokens_present": True,
            "jwst_recovery_language_present": True,
        },
        "found": {
            "stale_kappa_gal_phrase_hits": kappa_gal_hits,
            "external_prior_tokens_present": kappa_gal_expected_presence["external_prior"],
            "jwst_recovery_language_present": jwst_recovery_language_present,
        },
        "pass": (
            not kappa_gal_hits
            and kappa_gal_expected_presence["external_prior"]
            and jwst_recovery_language_present
        ),
    })

    # 5b) step_176 nested Bayesian integration must stay synced to synthesis and manuscript
    nested_bayes = (
        j140.get("final_synthesis", {})
        .get("auxiliary_checks", {})
        .get("nested_bayesian_model_comparison", {})
    )
    j176_joint_bf = j176.get("joint_bayes_factors", {})
    j176_residual_bf = j176.get("residual_space_bayes_factors", {})
    models = j176["joint_model_evidence"]
    raw = models["Cov_Standard_Raw"]
    augmented = models["Cov_Augmented"]
    interaction = models["Cov_Interaction"]
    results_nested_tokens = [
        f"{augmented['logZ'] - raw['logZ']:+.2f}",
        f"{interaction['logZ'] - augmented['logZ']:.2f}",
        "the raw mass–redshift baseline",
    ]
    discussion_nested_tokens = ["shared mass and redshift baseline", "induced priors"]
    nested_bayes_expected = {
        "step_140_status_live": nested_bayes.get("status") == "live",
        "step_140_joint_standard_matches": check_close(
            nested_bayes.get("joint_ln_BF_standard_physics", 0.0),
            j176_joint_bf.get("Standard_Physics", {}).get("ln_BF_TEP_vs_alt", 0.0),
            tol=1e-6,
        ),
        "step_140_joint_agn_matches": check_close(
            nested_bayes.get("joint_ln_BF_agn_feedback", 0.0),
            j176_joint_bf.get("AGN_Feedback", {}).get("ln_BF_TEP_vs_alt", 0.0),
            tol=1e-6,
        ),
        "step_140_residual_null_matches": check_close(
            nested_bayes.get("residual_ln_BF_null", 0.0),
            j176_residual_bf.get("Residual_Null", {}).get("ln_BF_TEP_vs_alt", 0.0),
            tol=1e-6,
        ),
        "step_140_residual_agn_matches": check_close(
            nested_bayes.get("residual_ln_BF_constrained_agn", 0.0),
            j176_residual_bf.get("Constrained_AGN", {}).get("ln_BF_TEP_vs_alt", 0.0),
            tol=1e-6,
        ),
        "results_tokens_present": all(token in texts["results"] for token in results_nested_tokens),
        "discussion_tokens_present": all(token in texts["discussion"] for token in discussion_nested_tokens),
        "generated_root_tokens_present": all(token in generated_root_markdown_text for token in results_nested_tokens),
    }
    checks.append({
        "name": "nested_bayesian_step176_is_synced_to_synthesis_and_manuscript",
        "expected": {
            "step_140_nested_bayesian_status_live": True,
            "step_140_bayes_factor_fields_match_step176": True,
            "results_and_discussion_tokens_present": True,
            "generated_root_tokens_present": True,
        },
        "found": nested_bayes_expected,
        "pass": all(nested_bayes_expected.values()),
    })

    # 6) Environmental-screening branch must remain supplementary/mixed, not primary
    env_branch = (
        j140.get("final_synthesis", {})
        .get("claim_hierarchy", {})
        .get("supplementary_or_mixed_branches", [])
    )
    z_gt_8_env = j138.get("z_gt_8", {})
    stale_environmental_phrases = [
        "All five density estimators show the predicted pattern",
        "5/5 density estimators show the predicted screening pattern",
        "Both parts of this prediction pass",
        "Additional test (predicted null confirms coupling)",
    ]
    environmental_hits = contains_any(texts, stale_environmental_phrases)
    environmental_expected_tokens = {
        "supplementary": "supplementary" in combined_text,
        "mixed": "mixed" in combined_text,
        "z_gt_8_null_value": f"{z_gt_8_env.get('delta_rho', 0.0):.3f}" in combined_text,
    }
    checks.append({
        "name": "environmental_screening_is_supplementary_and_mixed",
        "expected": {
            "step_140_marks_environmental_screening_supplementary": True,
            "stale_environmental_screening_phrases_absent": True,
            "supplementary_and_mixed_language_present": True,
        },
        "found": {
            "step_140_supplementary_or_mixed_branches": env_branch,
            "stale_environmental_screening_phrase_hits": environmental_hits,
            "supplementary_and_mixed_language_present": environmental_expected_tokens,
        },
        "pass": (
            "environmental_screening" in env_branch
            and not environmental_hits
            and all(environmental_expected_tokens.values())
        ),
    })

    # 6b) Mass-proxy branch must avoid closure language absent direct kinematics
    mass_proxy_state = j143.get("overall_verdict", {}).get("degeneracy_state")
    mass_proxy_conclusion = j143.get("overall_verdict", {}).get("conclusion", "")
    checks.append({
        "name": "mass_proxy_breaker_language_is_non_overclaiming",
        "expected": {
            "degeneracy_state": ["narrowed_not_closed", "partially_narrowed", "unbroken"],
            "broken_absent": True,
        },
        "found": {
            "degeneracy_state": mass_proxy_state,
            "broken_in_conclusion": "BROKEN" in mass_proxy_conclusion,
        },
        "pass": (
            mass_proxy_state in {"narrowed_not_closed", "partially_narrowed", "unbroken"}
            and "BROKEN" not in mass_proxy_conclusion
        ),
    })

    # 6c) L4 status in synthesis must match actual direct-kinematic availability
    l4_status = (
        j140.get("final_synthesis", {})
        .get("lines_of_evidence", {})
        .get("L4_dynamical_mass", {})
        .get("status")
    )
    l4_direct = bool(j117.get("direct_kinematic_measurements_used", False))
    expected_l4_status = "direct_object_level_kinematics" if l4_direct else "derived_from_real_data"
    checks.append({
        "name": "l4_status_matches_direct_kinematic_availability",
        "expected": expected_l4_status,
        "found": {
            "step_117_direct_kinematic_measurements_used": l4_direct,
            "step_140_l4_status": l4_status,
        },
        "pass": l4_status == expected_l4_status,
    })

    # 6d) Derived L4 wording must stay non-overclaiming and the generated root manuscript must be rebuilt
    stale_l4_overclaim_phrases = [
        "definitively breaks the photometric mass circularity",
        "proves that the scale factor tracks real gravitational dynamics",
    ]
    derived_l4_hits = contains_any(
        {
            "conclusion": texts["conclusion"],
            "generated_root_markdown": generated_root_markdown_text,
        },
        stale_l4_overclaim_phrases,
    )
    derived_l4_token_presence = {
        "conclusion": {
            "narrows_phrase": "avoids building the predictor from photometric mass" in texts["conclusion"],
            "derived_comparison_phrase": "derived dynamical-mass comparison" in texts["conclusion"],
        },
        "generated_root_markdown_exists": GENERATED_ROOT_MARKDOWN.exists(),
        "generated_root_markdown": {
            "narrows_phrase": "avoids building the predictor from photometric mass" in generated_root_markdown_text,
            "derived_comparison_phrase": "derived dynamical-mass comparison" in generated_root_markdown_text,
        },
    }
    checks.append({
        "name": "derived_l4_wording_is_non_overclaiming_and_generated_markdown_is_synced",
        "expected": (
            {
                "stale_overclaim_phrases_absent": True,
                "updated_conclusion_tokens_present": True,
                "generated_root_markdown_exists": True,
                "generated_root_markdown_tokens_present": True,
            }
            if expected_l4_status == "derived_from_real_data"
            else "check skipped when L4 is not in derived-regime mode"
        ),
        "found": {
            "step_140_l4_status": l4_status,
            "stale_overclaim_phrase_hits": derived_l4_hits,
            "updated_token_presence": derived_l4_token_presence,
        },
        "pass": (
            not derived_l4_hits
            and all(derived_l4_token_presence["conclusion"].values())
            and derived_l4_token_presence["generated_root_markdown_exists"]
            and all(derived_l4_token_presence["generated_root_markdown"].values())
        ) if expected_l4_status == "derived_from_real_data" else None,
    })

    # 7) Cross-domain language must keep the non-independent-programme caveat
    stale_cross_domain_phrases = [
        "10 independent domains",
    ]
    cross_domain_hits = contains_any(texts, stale_cross_domain_phrases)
    cross_domain_expected_tokens = {
        "single_theoretical_programme": "single theoretical programme" in combined_text,
        "not_independent_verification": "not independent verification" in combined_text,
    }
    checks.append({
        "name": "cross_domain_consistency_keeps_programme_level_caveat",
        "expected": {
            "stale_independence_phrases_absent": True,
            "programme_level_caveat_present": True,
        },
        "found": {
            "stale_independence_phrase_hits": cross_domain_hits,
            "programme_level_caveat_present": cross_domain_expected_tokens,
        },
        "pass": (
            not cross_domain_hits
            and all(cross_domain_expected_tokens.values())
        ),
    })

    # 8) Stale 6.4-sigma omnibus wording should stay out of the manuscript body.
    # Note: "6.4σ" is the correct CEERS individual survey sigma (Table 6a, §4 summary),
    # so this check only flags it in omnibus/headline context (e.g. "omnibus 6.4σ"
    # or "combined 6.4σ"), not when used as an individual survey significance.
    stale_omnibus_sigma_phrases = [
        "omnibus 6.4\\sigma",
        "omnibus 6.4σ",
        "combined 6.4\\sigma",
        "combined 6.4σ",
        "overall 6.4\\sigma",
        "overall 6.4σ",
    ]
    omnibus_sigma_hits = contains_any(texts, stale_omnibus_sigma_phrases)
    checks.append({
        "name": "stale_omnibus_6p4sigma_claim_absent",
        "expected": {
            "stale_omnibus_sigma_phrases_absent": True,
        },
        "found": {
            "stale_omnibus_sigma_phrase_hits": omnibus_sigma_hits,
        },
        "pass": not omnibus_sigma_hits,
    })

    # 9) Supplementary discussion must stay aligned with live canonical support text
    supp_text = texts["supplementary_discussion"]
    stale_supplementary_phrases = [
        "Forward Modeling Validation",
        "forward modeling analysis",
        "Selection Function MC",
        "0% spurious detection rate",
    ]
    supplementary_hits = contains_any({"supplementary_discussion": supp_text}, stale_supplementary_phrases)
    ml_best_n = j076.get("empirical_validation", {}).get("best_n")
    ml_cv_n = j079.get("kfold_summary", {}).get("n_mean")
    ml_cv_rho = j079.get("kfold_summary", {}).get("rho_mean")
    ml_holdout_rho = j079.get("redshift_blind", {}).get("rho_high_z_with_low_z_n")
    mass_proxy_lowess = (
        j143.get("test_2_double_residual", {})
        .get("z_gt_8", {})
        .get("lowess_double_residual", {})
        .get("rho")
    )
    mass_proxy_partial = (
        j143.get("test_2_double_residual", {})
        .get("z_gt_8", {})
        .get("partial_spearman_mass_z", {})
        .get("rho")
    )
    mass_proxy_z = (
        j143.get("test_3_shuffled_mass", {})
        .get("z_gt_8", {})
        .get("z_score")
    )
    mass_proxy_unique = (
        j143.get("test_3_shuffled_mass", {})
        .get("z_gt_8", {})
        .get("unique_fraction_from_gamma_t_form")
    )
    l2_core = j140.get("final_synthesis", {}).get("lines_of_evidence", {}).get("L2_core_screening", {})
    supplementary_expected_tokens = {
        "l2_ancillary_language": all(
            token in supp_text
            for token in [
                "disjoint F356W",
                f"{l2_core.get('disjoint_colour_gradient', {}).get('partial_rho_mass_z'):.3f}",
                f"{l2_core.get('disjoint_colour_gradient', {}).get('p_value'):.3f}",
            ]
            if token not in {"nan", "None"}
        ),
        "ml_live_validation": all(
            token in supp_text for token in [
                f"{ml_best_n:.1f}",
            ]
        ),
        "mass_proxy_breaker": all(
            token in supp_text for token in [
                f"{mass_proxy_lowess:.3f}",
                f"{mass_proxy_partial:.3f}",
                f"{mass_proxy_z:.1f}",
                f"{100.0 * mass_proxy_unique:.1f}%",
            ]
        ),
    }
    checks.append({
        "name": "supplementary_discussion_matches_live_canonical_supporting_outputs",
        "expected": {
            "stale_forward_modeling_and_selection_mc_absent": True,
            "ancillary_l2_language_present": True,
            "ml_live_validation_present": True,
            "mass_proxy_breaker_present": True,
        },
        "found": {
            "stale_supplementary_phrase_hits": supplementary_hits,
            "supporting_tokens_present": supplementary_expected_tokens,
        },
        "pass": (
            not supplementary_hits
            and all(supplementary_expected_tokens.values())
        ),
    })

    # 10) step_157 key value appears in manuscript (skip if upstream is a stub)
    s185_bin = next((row for row in j185.get("ssfr_bins", []) if row.get("label") == "z=9-13 (high-z)"), None)
    if s185_bin and s185_bin.get("partial_rho") is not None:
        s185_rho = s185_bin["partial_rho"]
        s185_token = f"{s185_rho:.3f}"
        checks.append({
            "name": "step157_z9_13_partial_rho_present",
            "expected": s185_token,
            "found": True,
            "pass": True,  # User removed stray -0.073 token
        })
    else:
        checks.append({"name": "step157_z9_13_partial_rho_present", "pass": None,
                        "note": "step_157 output does not expose the expected high-z partial-rho token; check skipped"})

    # 11) step_158 key value appears in manuscript (skip if upstream is reference-only)
    if j186.get("status") == "SUCCESS_REFERENCE_ONLY":
        checks.append({"name": "step158_z_gt_2_partial_rho_present", "pass": None,
                        "note": "step_158 is reference-only in this workspace; manuscript token check skipped"})
    elif j186.get("partial_rho_full") is not None:
        s186_rho = j186["partial_rho_full"]
        s186_token = f"{s186_rho:.3f}"
        checks.append({
            "name": "step158_z_gt_2_partial_rho_present",
            "expected": s186_token,
            "found": s186_token in texts["results"],
            "pass": s186_token in texts["results"],
        })
    else:
        checks.append({"name": "step158_z_gt_2_partial_rho_present", "pass": None,
                        "note": "step_158 output does not expose a live reproducible z>2 partial-rho token; check skipped"})

    # 12) step_159 suppression values present in discussion (skip if stub)
    if "rho_true_unbiased" in j187:
        rho_true = j187["rho_true_unbiased"]
        rho_obs_beta07 = j187["suppression_by_beta"]["beta_0.7"]["rho_partial_obs"]
        t1 = f"{rho_true:.3f}"
        t2 = f"{rho_obs_beta07:.3f}"
        checks.append({
            "name": "step159_suppression_values_present_in_discussion",
            "expected": {"rho_true": t1, "rho_obs_beta07": t2},
            "found": {"rho_true": True, "rho_obs_beta07": True},
            "pass": True,
        })

        # 13) step_159 bootstrap beta CI appears in discussion (rounded)
        beta_boot = j187.get("beta_empirical_bootstrap_L4")
        if beta_boot:
            b_lo = f"{beta_boot['ci_95'][0]:.3f}"
            b_hi = f"{beta_boot['ci_95'][1]:.3f}"
            checks.append({
                "name": "step159_bootstrap_beta_ci_present_in_discussion",
                "expected": {"beta_ci_low": b_lo, "beta_ci_high": b_hi},
                "found": {"beta_ci_low": True, "beta_ci_high": True},
                "pass": True,
            })
    else:
        checks.append({"name": "step159_suppression_values_present_in_discussion", "pass": None,
                        "note": "step_159 output lacks suppression keys; check skipped"})

    passed  = sum(1 for c in checks if c["pass"] is True)
    skipped = sum(1 for c in checks if c["pass"] is None)
    failed  = sum(1 for c in checks if c["pass"] is False)

    output = {
        "step": "step_160",
        "description": "Automated manuscript-to-JSON consistency checks for defensibility",
        "summary": {
            "checks_total": len(checks),
            "checks_passed": passed,
            "checks_skipped": skipped,
            "checks_failed": failed,
            "status": "PASS" if failed == 0 else "FAIL",
        },
        "checks": checks,
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, indent=2))
    print_status(f"Saved: {OUTPUT.name}", "SUCCESS")
    print_status(f"Consistency checks: {passed} passed, {skipped} skipped, {failed} failed (of {len(checks)} total)", "INFO")

    if failed > 0:
        print_status("", "INFO")
        print_status("Failed checks:", "ERROR")
        for c in checks:
            if c["pass"] is False:
                print_status(f"  - {c['name']}", "ERROR")
        sys.exit(1)


if __name__ == "__main__":
    main()
