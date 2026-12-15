#!/usr/bin/env python3
"""Step 178: Diagnostics for the rank structure of the UNCOVER dust signal.

The shuffle tests object pairing, the placebo tests ordering, and the
sign-map simulation checks whether a smooth dust relation can give the
same pattern when scored against the TEP predictor.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.logger import TEPLogger, set_step_logger, print_status
from scripts.utils.tep_model import (
    compute_ml_response_self_consistent, high_redshift_sps_exponent,
    stellar_to_halo_mass_behroozi_like,
)

STEP_NUM = "178"
STEP_NAME = "circularity_breaker"
LOGS_PATH = PROJECT_ROOT / "logs"
OUTPUT_PATH = PROJECT_ROOT / "results" / "outputs"

LOGS_PATH.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

logger = TEPLogger(f"step_{STEP_NUM}", log_file_path=LOGS_PATH / f"step_{STEP_NUM}_{STEP_NAME}.log")
set_step_logger(logger)

N_SHUFFLES = 2000
RNG_SEED = 178


def _load_data():
    """Load the UNCOVER sample with R_ML already computed."""
    csv_path = PROJECT_ROOT / "results" / "interim" / "step_002_uncover_full_sample_tep.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"UNCOVER interim CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if "z_phot" in df.columns and "z" not in df.columns:
        df = df.rename(columns={"z_phot": "z"})
    if "dust" in df.columns and "Av" not in df.columns:
        df = df.rename(columns={"dust": "Av"})
    if "log_Mstar" not in df.columns and "log_mass" in df.columns:
        df = df.rename(columns={"log_mass": "log_Mstar"})
    return df


# ============================================================================
# TEST A: 2D Mass-Z Pairing Shuffle
# ============================================================================

def test_a_2d_shuffle(df, n_shuffles=N_SHUFFLES, seed=RNG_SEED):
    """Destroy object pairing with the same solver in both branches."""
    print_status(f"TEST A: 2D Mass-Z Pairing Shuffle ({n_shuffles} shuffles)", "INFO")

    # Use z > 8 subset where the signal is strongest
    mask = (df["z"] > 8) & df["Av"].notna() & df["log_Mstar"].notna()
    sub = df[mask].copy().reset_index(drop=True)
    n = len(sub)
    print_status(f"  z > 8 subset: N = {n}", "INFO")

    mass = sub["log_Mstar"].values
    z = sub["z"].values
    dust = sub["Av"].values

    exponent = high_redshift_sps_exponent(z)
    r_ml_obs, _ = compute_ml_response_self_consistent(mass, z, n_sps=exponent)
    rho_obs, p_obs = spearmanr(r_ml_obs, dust)
    print_status(f"  Observed rho(R_ML, dust) = {rho_obs:.4f}, p = {p_obs:.4e}", "INFO")

    rng = np.random.default_rng(seed)
    shuffled_rhos = []

    for _ in range(n_shuffles):
        # Shuffle the mass-z pairing: assign each galaxy's mass to a
        # different galaxy's redshift, then recompute R_ML
        shuffled_mass = rng.permutation(mass)
        r_ml_shuf, _ = compute_ml_response_self_consistent(shuffled_mass, z, n_sps=exponent)
        rho_shuf, _ = spearmanr(r_ml_shuf, dust)
        shuffled_rhos.append(rho_shuf)

    shuffled_rhos = np.array(shuffled_rhos)
    mean_shuf = float(np.mean(shuffled_rhos))
    std_shuf = float(np.std(shuffled_rhos))
    z_score = float((rho_obs - mean_shuf) / std_shuf) if std_shuf > 0 else 0.0
    n_extreme = int(np.sum(shuffled_rhos >= rho_obs))
    p_empirical = float((n_extreme + 1) / (len(shuffled_rhos) + 1))

    print_status(f"  Shuffled: mean = {mean_shuf:.4f}, std = {std_shuf:.4f}", "INFO")
    print_status(f"  Z-score = {z_score:.2f}, p_empirical = {p_empirical:.4e}", "INFO")

    return {
        "n": n,
        "rho_observed": float(rho_obs),
        "p_observed": float(p_obs),
        "rho_shuffled_mean": mean_shuf,
        "rho_shuffled_std": std_shuf,
        "rho_shuffled_ci_95": [float(np.percentile(shuffled_rhos, 2.5)),
                               float(np.percentile(shuffled_rhos, 97.5))],
        "z_score": z_score,
        "p_empirical": p_empirical,
        "n_shuffles": n_shuffles,
        "n_extreme": n_extreme,
        "interpretation": (
            "Object-pairing diagnostic. The shuffle also destroys ordinary "
            "mass–dust trends, so it provides no mechanism-specific comparison."
        ),
    }


# ============================================================================
# TEST B: Placebo R_ML (Wrong Functional Form)
# ============================================================================

def test_b_placebo_rml(df, n_shuffles=N_SHUFFLES, seed=RNG_SEED):
    """Construct a placebo R_ML with the same mass and z dependence but a
    different functional form (power-law instead of exponential).

    Real R_ML:  exp[K * (Psi - Psi_ref) * sqrt(1+z)]
        where Psi = M_h^{2/3}, K = kappa * ln(10) / (2.5 * n)

    Placebo R_ML:  (M_h / M_h_ref)^{0.3} * (1+z)^{0.5}
        A generic power-law in mass and z with no potential-depth structure.

    If the real R_ML significantly outperforms the placebo, the specific
    exponential functional form matters.  If they perform equally, the
    signal is just generic mass-z nonlinearity.

    The test uses a bootstrap to assess whether the difference
    rho_real - rho_placebo is significantly positive.
    """
    print_status("TEST B: Placebo R_ML (wrong functional form)", "INFO")

    mask = (df["z"] > 8) & df["Av"].notna() & df["log_Mstar"].notna()
    sub = df[mask].copy().reset_index(drop=True)
    n = len(sub)
    print_status(f"  z > 8 subset: N = {n}", "INFO")

    mass = sub["log_Mstar"].values
    z = sub["z"].values
    dust = sub["Av"].values

    log_mh = stellar_to_halo_mass_behroozi_like(mass, z)

    # Real R_ML — canonical bounded response column where available
    if "ml_response" in sub.columns:
        r_ml_real = sub["ml_response"].values
    else:
        r_ml_real, _ = compute_ml_response_self_consistent(
            mass, z, n_sps=high_redshift_sps_exponent(z)
        )
    rho_real, p_real = spearmanr(r_ml_real, dust)

    # Placebo R_ML: power-law in M_h and (1+z), no potential-depth structure
    # Calibrated to have similar dynamic range as the real R_ML
    log_mh_ref = 12.0
    r_ml_placebo = np.power(10.0 ** (log_mh - log_mh_ref), 0.3) * np.power(1.0 + z, 0.5)
    rho_placebo, p_placebo = spearmanr(r_ml_placebo, dust)

    print_status(f"  Real R_ML:     rho = {rho_real:.4f}, p = {p_real:.4e}", "INFO")
    print_status(f"  Placebo R_ML:  rho = {rho_placebo:.4f}, p = {p_placebo:.4e}", "INFO")

    # Bootstrap the difference
    rng = np.random.default_rng(seed)
    delta_rhos = []
    real_rhos = []
    placebo_rhos = []

    for _ in range(n_shuffles):
        idx = rng.integers(0, n, size=n)
        rho_r, _ = spearmanr(r_ml_real[idx], dust[idx])
        rho_p, _ = spearmanr(r_ml_placebo[idx], dust[idx])
        real_rhos.append(rho_r)
        placebo_rhos.append(rho_p)
        delta_rhos.append(rho_r - rho_p)

    real_rhos = np.array(real_rhos)
    placebo_rhos = np.array(placebo_rhos)
    delta_rhos = np.array(delta_rhos)

    delta_mean = float(np.mean(delta_rhos))
    delta_ci = [float(np.percentile(delta_rhos, 2.5)), float(np.percentile(delta_rhos, 97.5))]
    frac_real_better = float(np.mean(delta_rhos > 0))

    print_status(f"  Delta rho (real - placebo): mean = {delta_mean:.4f}, "
                 f"95% CI = [{delta_ci[0]:.4f}, {delta_ci[1]:.4f}]", "INFO")
    print_status(f"  Fraction real > placebo: {frac_real_better:.3f}", "INFO")

    return {
        "n": n,
        "rho_real": float(rho_real),
        "p_real": float(p_real),
        "rho_placebo": float(rho_placebo),
        "p_placebo": float(p_placebo),
        "delta_rho_mean": delta_mean,
        "delta_rho_ci_95": delta_ci,
        "fraction_real_better": frac_real_better,
        "real_rho_bootstrap_mean": float(np.mean(real_rhos)),
        "placebo_rho_bootstrap_mean": float(np.mean(placebo_rhos)),
        "n_bootstrap": n_shuffles,
        "interpretation": (
            "This compares two orderings. Spearman correlation is invariant "
            "under the exponential of the same latent score."
        ),
    }


# ============================================================================
# TEST C: Mass-Independent Subsets
# ============================================================================

def test_c_narrow_mass_bins(df, n_draws=4000):
    """Compare the observed sign map with a smooth mass/redshift dust null."""
    sub = df.loc[df['z'].gt(4) & df['log_Mstar'].between(8, 10, inclusive='left')]
    sub = sub.dropna(subset=['Av', 'log_Mstar', 'z'])
    m, z, dust = (sub[c].to_numpy() for c in ['log_Mstar', 'z', 'Av'])
    exponent = high_redshift_sps_exponent(z)
    response, _ = compute_ml_response_self_consistent(m, z, n_sps=exponent)

    design = np.column_stack([np.ones(len(m)), m - 9, z - 6, (m - 9)**2, (z - 6)**2])
    coefficients = np.linalg.lstsq(design, dust, rcond=None)[0]
    expected_dust = np.einsum('ij,j->i', design, coefficients)
    scatter = dust - expected_dust
    rng = np.random.default_rng(20261129)
    bins = {}
    matches = []
    for low in (8, 8.5, 9, 9.5):
        use = (m >= low) & (m < low + 0.5)
        if use.sum() < 20:
            continue
        r, p = spearmanr(response[use], dust[use])
        lower, _ = compute_ml_response_self_consistent(m[use], z[use] - .001, n_sps=exponent[use])
        upper, _ = compute_ml_response_self_consistent(m[use], z[use] + .001, n_sps=exponent[use])
        simulated = expected_dust[use, None] + rng.choice(
            scatter[use], size=(use.sum(), n_draws), replace=True
        )
        draws = rankdata(simulated, axis=0)
        draws -= draws.mean(axis=0)
        ranks = rankdata(response[use])
        ranks -= ranks.mean()
        matching_sign = np.sign(np.einsum('i,ij->j', ranks, draws)) == np.sign(r)
        matches.append(matching_sign)
        bins[f'[{low}, {low + 0.5})'] = {
            'n': int(use.sum()),
            'rho_rml_dust': float(r), 'p_rml_dust': float(p),
            'rho_z_dust': float(spearmanr(z[use], dust[use]).statistic),
            'fixed_mass_derivative_positive_fraction': float(np.mean(upper > lower)),
            'null_matching_sign_fraction': float(np.mean(matching_sign)),
        }
    return {
        'bins': bins,
        'n_bins_tested': len(bins),
        'null_draws': n_draws,
        'null_all_measured_signs_fraction': float(np.mean(np.all(matches, axis=0))) if matches else None,
        'interpretation': 'A dataset-calibrated counterexample to sign-map specificity. The simulation includes ordinary smooth mass and redshift trends and no TEP response in the dust model.',
    }


# ============================================================================
# Main
# ============================================================================

def main():
    print_status("=" * 70, "INFO")
    print_status(f"STEP {STEP_NUM}: Circular Mass Loop Breaker", "INFO")
    print_status("=" * 70, "INFO")

    try:
        df = _load_data()
    except FileNotFoundError as e:
        print_status(str(e), "ERROR")
        return

    print_status(f"Loaded N = {len(df)} galaxies", "INFO")

    results = {
        "step": int(STEP_NUM),
        "name": STEP_NAME,
        "description": (
            "Direct tests targeting the circular mass loop criticism: "
            "2D mass-z shuffle, placebo R_ML with wrong functional form, "
            "and narrow mass bin subsets."
        ),
    }

    # Test A: 2D Mass-Z Pairing Shuffle
    try:
        results["test_a_2d_shuffle"] = test_a_2d_shuffle(df)
    except Exception as e:
        print_status(f"Test A failed: {e}", "ERROR")
        results["test_a_2d_shuffle"] = {"error": str(e)}

    # Test B: Placebo R_ML
    try:
        results["test_b_placebo_rml"] = test_b_placebo_rml(df)
    except Exception as e:
        print_status(f"Test B failed: {e}", "ERROR")
        results["test_b_placebo_rml"] = {"error": str(e)}

    # Test C: Narrow Mass Bins
    try:
        results["test_c_narrow_mass_bins"] = test_c_narrow_mass_bins(df)
    except Exception as e:
        print_status(f"Test C failed: {e}", "ERROR")
        results["test_c_narrow_mass_bins"] = {"error": str(e)}

    results["overall"] = {
        "assessment": (
            "The three tests describe object pairing and rank structure. "
            "The mass-bin null directly tests whether the reported sign pattern "
            "is specific to the response."
        ),
    }
    print_status(results["overall"]["assessment"], "INFO")

    out_json = OUTPUT_PATH / f"step_{STEP_NUM}_{STEP_NAME}.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print_status(f"\nSaved: {out_json}", "SUCCESS")


if __name__ == "__main__":
    main()
