#!/usr/bin/env python3
# Estimated runtime from last full canonical run (2026-03-09 15:52 UTC; full pipeline 32m18s): 25m01s.
"""
TEP-JWST Step 162: TEP Concordance — Independent κ_gal Recovery

A critical evaluation of parameter universality: if TEP is a single-parameter theory with
Observable Response Coefficient κ_gal, then fitting κ_gal independently to different
astrophysical observables should yield consistent values, analogous to the CMB/BAO/SNe
cosmic concordance diagram.

Observables evaluated independently:
  1. Dust-t_eff correlation (UNCOVER, z>6): maximize Pearson R²(dust, t_eff^0.3)
  2. AGB threshold classification (UNCOVER, z>8): maximize F1 score for t_eff > 0.2 Gyr predicting A_V > 0.15
  3. Mass-sSFR structural inversion (UNCOVER): optimize mass correction to minimize high-z / low-z structural discrepancy
  4. Cross-survey dust scaling (CEERS + COSMOS-Web): maximize mean R² across surveys
  5. Kinematic tension resolution (all surveys): minimize residual unphysical mass excess

This approach tests whether the derived coupling constant is an overfitted parameter
for a specific dataset, or a fundamental property that generalizes across distinct physical domains.

Output:
  - results/outputs/step_162_l1_l3_independence.json
  - results/figures/figure_162_l1_l3_independence.png

Author: Matthew L. Smawfield
Date: February 2026
"""

import sys
import json
import os
from concurrent.futures import ThreadPoolExecutor  # Sandbox-safe parallel bootstrap workers
import multiprocessing as mp
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats



# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.logger import TEPLogger, set_step_logger, print_status
from scripts.utils.p_value_utils import format_p_value, safe_json_default
from scripts.utils.tep_model import (
    compute_ml_response_self_consistent, high_redshift_sps_exponent, cosmic_time_gyr,
)

STEP_NUM = "162"
STEP_NAME = "l1_l3_independence"

DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
RESULTS_INTERIM = PROJECT_ROOT / "results" / "interim"
OUTPUT_PATH = PROJECT_ROOT / "results" / "outputs"
FIGURES_PATH = PROJECT_ROOT / "results" / "figures"
LOGS_PATH = PROJECT_ROOT / "logs"

for p in [OUTPUT_PATH, FIGURES_PATH, LOGS_PATH]:
    p.mkdir(parents=True, exist_ok=True)

logger = TEPLogger(f"step_{STEP_NUM}", log_file_path=LOGS_PATH / f"step_{STEP_NUM}_{STEP_NAME}.log")
set_step_logger(logger)

# =============================================================================
# κ_gal GRID
# =============================================================================

KAPPA_GAL_GRID = np.linspace(1e5, 20e5, 100)
N_BOOT = int(os.getenv("TEP_KAPPA_BOOTSTRAPS", "50"))  # bootstrap iterations per observable
EXTERNAL_CEPHEID_KAPPA_GAL = 9.6e5
EXTERNAL_CEPHEID_KAPPA_GAL_SIGMA = 4.0e5
BOOTSTRAP_WORKERS = max(
    1,
    min(
        mp.cpu_count(),
        int(os.getenv("TEP_BOOTSTRAP_WORKERS", min(mp.cpu_count(), 10))),
    ),
)



def _gamma_t_from_base(gamma_base, alpha_0):
    # DEPRECATED STUB — do not use. All observables now use _t_eff_for_alpha
    # which calls compute_gamma_t correctly with the kappa grid value.
    raise NotImplementedError("Use _t_eff_for_alpha instead.")


def _t_eff_from_base(gamma_base, t_cosmic, alpha_0):
    # DEPRECATED STUB — do not use.
    raise NotImplementedError("Use _t_eff_for_alpha instead.")


def _run_bootstrap_batches(executor, worker, *worker_args, n_boot=N_BOOT, seed0=42):
    seed_batches = [
        batch.tolist()
        for batch in np.array_split(
            np.arange(seed0, seed0 + n_boot, dtype=int),
            min(BOOTSTRAP_WORKERS, max(n_boot, 1)),
        )
        if len(batch) > 0
    ]
    if executor is None:
        boot_alphas = []
        for seed_batch in seed_batches:
            boot_alphas.extend(worker(seed_batch, *worker_args))
        return np.asarray(boot_alphas, dtype=float)

    futures = [executor.submit(worker, seed_batch, *worker_args) for seed_batch in seed_batches]
    boot_alphas = []
    for future in futures:
        boot_alphas.extend(future.result())
    return np.asarray(boot_alphas, dtype=float)


# The previous n=0.7 response and 0.45 sSFR suppression imply m=0.25.
# Keep that SFR exponent and use the catalog's population exponent for mass.
SFR_RESPONSE_EXPONENT = 0.25


def _response_grid(mass, redshift):
    """Precompute fixed per-galaxy predictions for the entire coupling grid."""
    exponent = high_redshift_sps_exponent(redshift)
    return np.stack([
        compute_ml_response_self_consistent(
            mass, redshift, kappa=kappa, n_sps=exponent
        )[0]
        for kappa in KAPPA_GAL_GRID
    ])


def _time_grid(mass, redshift):
    return np.maximum(_response_grid(mass, redshift) * cosmic_time_gyr(redshift), .001)


def _corrected_ssfr_grid(mass, redshift, ssfr):
    log_r = np.log10(_response_grid(mass, redshift))
    exponent = high_redshift_sps_exponent(redshift)
    return mass - exponent * log_r, ssfr + (exponent - SFR_RESPONSE_EXPONENT) * log_r


# =============================================================================
# LOAD DATA
# =============================================================================

def load_uncover():
    path = RESULTS_INTERIM / "step_002_uncover_full_sample_tep.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df.dropna(subset=["log_Mstar", "dust", "z_phot"])
    return df


def load_ceers():
    path = DATA_INTERIM / "ceers_highz_sample.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df.dropna(subset=["log_Mstar", "dust", "z_phot"])
    return df


def load_cosmosweb():
    path = DATA_INTERIM / "cosmosweb_highz_sample.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df.dropna(subset=["log_Mstar", "dust", "z_phot"])
    return df


def _f1(y_true, y_pred):
    positive = np.sum(y_true) + np.sum(y_pred, axis=1)
    matched = np.sum(y_true & y_pred, axis=1)
    return 2 * matched / np.maximum(positive, 1)


def _r2_profile(y, predictors):
    centered_y = y - y.mean()
    centered = predictors - predictors.mean(axis=1, keepdims=True)
    den = np.einsum("ij,ij->i", centered, centered) * np.sum(centered_y**2)
    covariance = np.einsum("ij,j->i", centered, centered_y)
    return np.divide(covariance**2, den, out=np.zeros_like(den), where=den > 0)


def _ssfr_profile(corrected_mass, corrected_ssfr, reference_rho):
    return np.array([
        -abs(stats.spearmanr(mass, ssfr).statistic - reference_rho)
        for mass, ssfr in zip(corrected_mass, corrected_ssfr)
    ])


def _boot_worker_obs1_new(seeds, dust, predictors):
    best = []
    for seed in seeds:
        idx = np.random.default_rng(seed).integers(0, len(dust), len(dust))
        best.append(KAPPA_GAL_GRID[np.argmax(_r2_profile(dust[idx], predictors[:, idx]))])
    return best


def _boot_worker_obs2_new(seeds, dusty, predictions):
    best = []
    for seed in seeds:
        idx = np.random.default_rng(seed).integers(0, len(dusty), len(dusty))
        best.append(KAPPA_GAL_GRID[np.argmax(_f1(dusty[idx], predictions[:, idx]))])
    return best


def _boot_worker_obs3_new(seeds, corrected_mass, corrected_ssfr, low_mass, low_ssfr):
    best = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        low = rng.integers(0, len(low_mass), len(low_mass))
        high = rng.integers(0, corrected_mass.shape[1], corrected_mass.shape[1])
        reference = stats.spearmanr(low_mass[low], low_ssfr[low]).statistic
        profile = _ssfr_profile(corrected_mass[:, high], corrected_ssfr[:, high], reference)
        best.append(KAPPA_GAL_GRID[np.argmax(profile)])
    return best


def _boot_worker_obs4_new(seeds, surveys):
    best = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        scores = []
        for dust, predictors in surveys:
            # A draw holds the galaxies fixed across the entire kappa grid.
            idx = rng.integers(0, len(dust), len(dust))
            scores.append(_r2_profile(dust[idx], predictors[:, idx]))
        best.append(KAPPA_GAL_GRID[np.argmax(np.mean(scores, axis=0))])
    return best


def _boot_worker_obs5_new(seeds, squared_excess):
    best = []
    for seed in seeds:
        n = squared_excess.shape[1]
        idx = np.random.default_rng(seed).integers(0, n, n)
        best.append(KAPPA_GAL_GRID[np.argmin(squared_excess[:, idx].sum(axis=1))])
    return best


# =============================================================================
# OBSERVABLE 1: Dust–Γ_t Correlation (UNCOVER z>8)
# =============================================================================

def obs1_dust_teff_r2(df_uncover, bootstrap_executor=None):
    """For each kappa, compute squared Pearson correlation of dust with t_eff**0.3 at z>6, M*>10^8.5."""
    print_status("  Observable 1: Dust-t_eff Correlation (UNCOVER z>6, M*>8.5)", "INFO")
    sub = df_uncover[(df_uncover["z_phot"] > 6) & (df_uncover["log_Mstar"] > 8.5)].copy()
    sub = sub.dropna(subset=["dust"])
    log_M = sub["log_Mstar"].values
    z = sub["z_phot"].values
    dust = sub["dust"].values
    n = len(sub)
    print_status(f"    N = {n}", "INFO")

    predictors = _time_grid(log_M, z)**0.3
    profile = _r2_profile(dust, predictors)

    best_idx = np.argmax(profile)
    best_alpha = KAPPA_GAL_GRID[best_idx]
    best_r = np.sqrt(profile[best_idx])

    # Bootstrap
    print_status("    Bootstrapping CI...", "INFO")
    boot_alphas = _run_bootstrap_batches(
        bootstrap_executor,
        _boot_worker_obs1_new, dust, predictors,
    )

    ci_lo, ci_hi = np.percentile(boot_alphas, [16, 84])  # 1-sigma

    print_status(f"    Best kappa_gal = {best_alpha:.3e} [{ci_lo:.3e}, {ci_hi:.3e}], rho = {best_r:.3f}", "SUCCESS")

    return {
        "name": "Dust-t_eff transformed Pearson correlation (UNCOVER z>6)",
        "short": "Dust-t_eff",
        "kappa_gal_best": float(best_alpha),
        "kappa_gal_ci": [float(ci_lo), float(ci_hi)],
        "metric_best": float(best_r),
        "metric_name": "absolute Pearson r(dust, t_eff**0.3)",
        "n": int(n),
        "profile": profile.tolist(),
    }

def obs2_agb_threshold_f1(df_uncover, bootstrap_executor=None):
    """For each kappa, compute F1 of t_eff > 0.2 Gyr predicting dusty galaxies (A_V > 0.15)."""
    print_status("  Observable 2: AGB Threshold F1 (UNCOVER z>8)", "INFO")
    sub = df_uncover[df_uncover["z_phot"] > 8].copy()
    log_M = sub["log_Mstar"].values
    z = sub["z_phot"].values
    dust = sub["dust"].values
    n = len(sub)

    dust_threshold = 0.15
    y_true = (dust > dust_threshold).astype(int)
    print_status(f"    N = {n}, dust threshold = {dust_threshold:.3f}", "INFO")

    predictions = _time_grid(log_M, z) > 0.2
    profile = _f1(y_true, predictions)

    best_idx = np.argmax(profile)
    best_alpha = KAPPA_GAL_GRID[best_idx]
    best_f1 = profile[best_idx]

    # Bootstrap
    print_status("    Bootstrapping CI...", "INFO")
    boot_alphas = _run_bootstrap_batches(
        bootstrap_executor,
        _boot_worker_obs2_new, y_true, predictions,
    )

    ci_lo, ci_hi = np.percentile(boot_alphas, [16, 84])

    print_status(f"    Best kappa_gal = {best_alpha:.3e} [{ci_lo:.3e}, {ci_hi:.3e}], F1 = {best_f1:.3f}", "SUCCESS")

    return {
        "name": "AGB Threshold F1 (UNCOVER z>8)",
        "short": "AGB F1",
        "kappa_gal_best": float(best_alpha),
        "kappa_gal_ci": [float(ci_lo), float(ci_hi)],
        "metric_best": float(best_f1),
        "metric_name": "F1",
        "n": int(n),
        "profile": profile.tolist(),
    }

def obs3_ssfr_inversion(df_uncover, bootstrap_executor=None):
    """For each kappa_gal grid value, compute delta rho = rho(M*, sSFR, z>7) - rho(M*, sSFR, z<6)."""
    print_status("  Observable 3: Mass-sSFR Inversion (UNCOVER M*>8.5)", "INFO")
    df = df_uncover.dropna(subset=["log_ssfr"]).copy()
    df = df[df["log_Mstar"] > 8.5]
    low = df[(df["z_phot"] >= 4) & (df["z_phot"] < 6)]
    high = df[(df["z_phot"] >= 7) & (df["z_phot"] < 10)]
    n_low, n_high = len(low), len(high)
    print_status(f"    N_low = {n_low}, N_high = {n_high}", "INFO")

    rho_low_obs, _ = stats.spearmanr(low["log_Mstar"], low["log_ssfr"])
    rho_high_obs, _ = stats.spearmanr(high["log_Mstar"], high["log_ssfr"])
    delta_obs = rho_high_obs - rho_low_obs
    print_status(f"    Observed: rho_low = {rho_low_obs:.3f}, rho_high = {rho_high_obs:.3f}, delta_rho = {delta_obs:.3f}", "INFO")

    log_M_high = high["log_Mstar"].values
    z_high = high["z_phot"].values
    ssfr_high = high["log_ssfr"].values

    corrected_mass, corrected_ssfr = _corrected_ssfr_grid(log_M_high, z_high, ssfr_high)
    profile = _ssfr_profile(corrected_mass, corrected_ssfr, rho_low_obs)

    best_idx = np.argmax(profile)
    best_alpha = KAPPA_GAL_GRID[best_idx]
    best_residual = -profile[best_idx]

    # Bootstrap
    print_status("    Bootstrapping CI...", "INFO")
    boot_alphas = _run_bootstrap_batches(
        bootstrap_executor,
        _boot_worker_obs3_new, corrected_mass, corrected_ssfr,
        low["log_Mstar"].to_numpy(), low["log_ssfr"].to_numpy(),
    )

    ci_lo, ci_hi = np.percentile(boot_alphas, [16, 84])

    print_status(f"    Best kappa_gal = {best_alpha:.3e} [{ci_lo:.3e}, {ci_hi:.3e}], residual = {best_residual:.4f}", "SUCCESS")

    return {
        "name": "sSFR Inversion Correction (UNCOVER M*>8.5)",
        "short": "sSFR Inversion",
        "kappa_gal_best": float(best_alpha),
        "kappa_gal_ci": [float(ci_lo), float(ci_hi)],
        "metric_best": float(best_residual),
        "metric_name": "|delta_rho_corrected - rho_low|",
        "n": int(n_high),
        "profile": profile.tolist(),
    }

def obs4_cross_survey_r2(df_ceers, df_cosmosweb, bootstrap_executor=None):
    """For each kappa_gal grid value, compute mean Pearson R^2(dust, log t_eff) across surveys at z>7.0, M*>8.5."""
    print_status("  Observable 4: Cross-Survey Dust-t_eff R2 (CEERS + COSMOS-Web z>7)", "INFO")

    surveys = []
    for name, df in [("CEERS", df_ceers), ("COSMOS-Web", df_cosmosweb)]:
        if df is None:
            continue
        sub = df[(df["z_phot"] > 7.0) & (df["log_Mstar"] > 8.5)].copy()
        sub = sub.dropna(subset=["dust"])
        if len(sub) > 30:
            surveys.append((name, sub))
            print_status(f"    {name}: N = {len(sub)}", "INFO")

    if len(surveys) < 2:
        print_status("    Insufficient cross-survey data", "WARNING")
        return None

    boot_data = [
        (sub["dust"].to_numpy(), np.log10(_time_grid(sub["log_Mstar"].to_numpy(), sub["z_phot"].to_numpy())))
        for _, sub in surveys
    ]
    total_n = sum(len(dust) for dust, _ in boot_data)
    profile = np.mean([_r2_profile(dust, predictors) for dust, predictors in boot_data], axis=0)

    best_idx = np.argmax(profile)
    best_alpha = KAPPA_GAL_GRID[best_idx]
    best_r2 = profile[best_idx]

    # Bootstrap
    print_status("    Bootstrapping CI...", "INFO")
    boot_alphas = _run_bootstrap_batches(
        bootstrap_executor,
        _boot_worker_obs4_new, boot_data,
    )

    ci_lo, ci_hi = np.percentile(boot_alphas, [16, 84])

    print_status(f"    Best kappa_gal = {best_alpha:.3e} [{ci_lo:.3e}, {ci_hi:.3e}], mean R2 = {best_r2:.3f}", "SUCCESS")

    return {
        "name": "Cross-Survey Dust-t_eff R2 (CEERS + COSMOS-Web z>7.0)",
        "short": "Cross-Survey",
        "kappa_gal_best": float(best_alpha),
        "kappa_gal_ci": [float(ci_lo), float(ci_hi)],
        "metric_best": float(best_r2),
        "metric_name": "mean R2(dust, log t_eff)",
        "n": int(total_n),
        "profile": profile.tolist(),
    }

def obs5_impossible_resolution(df_uncover, df_ceers, df_cosmosweb, bootstrap_executor=None):
    """For each kappa_gal grid value, compute fraction of anomalous galaxies resolved."""
    print_status("  Observable 5: Anomalous Galaxy Resolution (all surveys z>7)", "INFO")

    frames = []
    for name, df in [("UNCOVER", df_uncover), ("CEERS", df_ceers), ("COSMOS-Web", df_cosmosweb)]:
        if df is None:
            continue
        sub = df[df["z_phot"] > 7].copy()
        sub = sub.dropna(subset=["log_Mstar"])
        if "z_phot" not in sub.columns:
            continue
        frames.append(sub[["log_Mstar", "z_phot"]])

    combined = pd.concat(frames, ignore_index=True)
    log_M = combined["log_Mstar"].values
    z = combined["z_phot"].values
    n = len(combined)
    print_status(f"    N = {n} galaxies at z>7", "INFO")

    def _lcdm_max_logMstar(z_arr):
        log_Mh_max = 13.5 - 0.5 * (z_arr - 6)
        log_Mh_max = np.clip(log_Mh_max, 10.5, 14.0)
        fb = 0.157
        eps = 0.3
        return log_Mh_max + np.log10(fb * eps)

    max_logM = _lcdm_max_logMstar(z)
    impossible_mask = log_M > max_logM
    n_impossible = np.sum(impossible_mask)
    print_status(f"    N_impossible = {n_impossible}", "INFO")

    if n_impossible == 0:
        return None

    log_M_impossible = log_M[impossible_mask]
    max_logM_impossible = max_logM[impossible_mask]
    z_impossible = z[impossible_mask]

    log_response = np.log10(_response_grid(log_M_impossible, z_impossible))
    corrected_mass = log_M_impossible - high_redshift_sps_exponent(z_impossible) * log_response
    squared_excess = np.maximum(corrected_mass - max_logM_impossible, 0)**2
    profile = -squared_excess.sum(axis=1)

    best_idx = np.argmax(profile)
    best_alpha = KAPPA_GAL_GRID[best_idx]
    best_loss = -profile[best_idx]

    # Bootstrap
    print_status("    Bootstrapping CI...", "INFO")
    boot_alphas = _run_bootstrap_batches(
        bootstrap_executor,
        _boot_worker_obs5_new, squared_excess,
    )

    ci_lo, ci_hi = np.percentile(boot_alphas, [16, 84])

    print_status(f"    Best kappa_gal = {best_alpha:.3e} [{ci_lo:.3e}, {ci_hi:.3e}], excess mass loss = {best_loss:.3f}", "SUCCESS")

    return {
        "name": "Anomalous Galaxy Mass Limit Resolution (z>7)",
        "short": "Mass Limit",
        "kappa_gal_best": float(best_alpha),
        "kappa_gal_ci": [float(ci_lo), float(ci_hi)],
        "metric_best": float(best_loss),
        "metric_name": "mass boundary excess loss",
        "n": int(n_impossible),
        "profile": profile.tolist(),
    }

def compute_concordance(observables):
    """Compute concordance statistics."""
    alphas = [o["kappa_gal_best"] for o in observables]
    sigmas = [(o["kappa_gal_ci"][1] - o["kappa_gal_ci"][0]) / 2.0 for o in observables]

    GRID_HALF_RANGE = (KAPPA_GAL_GRID[-1] - KAPPA_GAL_GRID[0]) / 2.0
    GRID_MIN = float(KAPPA_GAL_GRID[0])
    GRID_MAX = float(KAPPA_GAL_GRID[-1])
    
    # Minimum uncertainty floor: 5% of grid range prevents infinite weights
    SIGMA_FLOOR = 0.05 * (GRID_MAX - GRID_MIN)

    # Detect boundary-hit observables (incomplete likelihoods)
    boundary_hit_indices = [
        i for i, o in enumerate(observables)
        if abs(o["kappa_gal_best"] - GRID_MIN) < 1e3 or abs(o["kappa_gal_best"] - GRID_MAX) < 1e3
    ]

    # Identify smooth, informative observables:
    # Exclude:
    #   1. Threshold-metric observables (AGB F1, Mass Limit)
    #   2. Observables with flat posteriors (CI wider than half grid range)
    #   3. Boundary-hit observables (incomplete likelihoods)
    smooth_indices = [
        i for i, o in enumerate(observables)
        if o["short"] not in ["Mass Limit", "AGB F1"]
        and 0 < sigmas[i] < GRID_HALF_RANGE
        and i not in boundary_hit_indices
    ]

    # Flag which observables were excluded and why
    uninformative_shorts = [observables[i]["short"] for i in range(len(observables))
                            if i not in smooth_indices]
    boundary_hit_shorts = [observables[i]["short"] for i in boundary_hit_indices]

    alpha_wm = sigma_wm = chi2 = p_concordance = max_tension = None
    ndof = max(len(smooth_indices) - 1, 0)
    if smooth_indices:
        estimates = np.asarray([alphas[i] for i in smooth_indices])
        uncertainty = np.asarray([max(sigmas[i], SIGMA_FLOOR) for i in smooth_indices])
        weights = 1 / uncertainty**2
        alpha_wm = float(np.average(estimates, weights=weights))
        sigma_wm = float(np.sqrt(1 / weights.sum()))
        if ndof:
            chi2 = float(np.sum(((estimates - alpha_wm) / uncertainty)**2))
            p_concordance = float(max(stats.chi2.sf(chi2, ndof), 1e-300))
            separations = np.abs(estimates[:, None] - estimates)
            pairwise_sigma = np.hypot(uncertainty[:, None], uncertainty)
            max_tension = float(np.max(separations / pairwise_sigma))

    return {
        "kappa_gal_weighted_mean": alpha_wm,
        "kappa_gal_weighted_sigma": sigma_wm,
        "chi2_concordance": chi2,
        "ndof": ndof,
        "p_concordance": p_concordance,
        "max_pairwise_tension_sigma": max_tension,
        "concordant": p_concordance > 0.05 if p_concordance is not None else None,
        "individual_alphas": alphas,
        "individual_sigmas": sigmas,
        "uninformative_observables": uninformative_shorts,
        "boundary_hit_observables": boundary_hit_shorts,
        "n_informative": len(smooth_indices),
        "sigma_floor": SIGMA_FLOOR,
    }


# =============================================================================
# FIGURE
# =============================================================================

def generate_figure(observables, concordance, output_path):
    """Generate the TEP Concordance Diagram."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [2, 3]})

    # ---- Panel 1: Concordance whisker plot ----
    ax1 = axes[0]
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6", "#f39c12"]
    y_positions = list(range(len(observables)))

    for i, obs in enumerate(observables):
        ci = obs["kappa_gal_ci"]
        best = obs["kappa_gal_best"]
        color = colors[i % len(colors)]

        # Error bar (clamp to avoid negative xerr from bootstrap edge effects)
        xerr_lo = max(best - ci[0], 0.0)
        xerr_hi = max(ci[1] - best, 0.0)
        ax1.errorbar(
            best, i, xerr=[[xerr_lo], [xerr_hi]],
            fmt=">" if best == KAPPA_GAL_GRID[-1] else "<" if best == KAPPA_GAL_GRID[0] else "o",
            color=color, markersize=8, capsize=5, linewidth=2,
            label=obs["short"]
        )

    # Weighted mean band
    wm = concordance["kappa_gal_weighted_mean"]
    ws = concordance["kappa_gal_weighted_sigma"]
    if wm is not None:
        ax1.axvspan(wm - ws, wm + ws, alpha=0.15, color="gray", zorder=0)
        ax1.axvline(wm, color="gray", linestyle="--", linewidth=1.5, alpha=0.7)

    # Cepheid KAPPA_GAL = 9.6e5 ± 4.0e5
    ax1.axvspan(EXTERNAL_CEPHEID_KAPPA_GAL - EXTERNAL_CEPHEID_KAPPA_GAL_SIGMA, EXTERNAL_CEPHEID_KAPPA_GAL + EXTERNAL_CEPHEID_KAPPA_GAL_SIGMA, alpha=0.08, color="orange", zorder=0)
    ax1.axvline(EXTERNAL_CEPHEID_KAPPA_GAL, color="orange", linestyle=":", linewidth=1.5, alpha=0.7,
                label="External Cepheid κ_gal")

    ax1.set_yticks(y_positions)
    ax1.set_yticklabels([o["short"] for o in observables], fontsize=10)
    ax1.set_xlabel("κ_gal (mag)", fontsize=12)
    ax1.set_title("Coupling grid maxima and bootstrap intervals", fontsize=11)
    ax1.legend(fontsize=8, loc="lower right")
    ax1.set_xlim(0, 20e5)
    ax1.invert_yaxis()

    # ---- Panel 2: Likelihood profiles ----
    ax2 = axes[1]
    for i, obs in enumerate(observables):
        profile = np.array(obs["profile"])
        color = colors[i % len(colors)]

        pmin, pmax = profile.min(), profile.max()
        profile_norm = (profile - pmin) / (pmax - pmin) if pmax - pmin > 1e-10 else np.full_like(profile, .5)

        ax2.plot(KAPPA_GAL_GRID, profile_norm, color=color, linewidth=2,
                 label=obs["short"], alpha=0.85)

    if wm is not None:
        ax2.axvline(wm, color="gray", linestyle="--", linewidth=1.5, alpha=0.7, label="Weighted mean")
    ax2.axvline(EXTERNAL_CEPHEID_KAPPA_GAL, color="orange", linestyle=":", linewidth=1.5, alpha=0.7,
                label="External Cepheid κ_gal")

    ax2.set_xlabel("κ_gal (mag)", fontsize=12)
    ax2.set_ylabel("Scaled fit score", fontsize=12)
    ax2.set_title("Exploratory fit profiles", fontsize=11)
    ax2.legend(fontsize=8, loc="upper right")
    ax2.set_xlim(0, 20e5)
    ax2.set_ylim(-0.05, 1.1)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print_status(f"Figure saved to {output_path}", "INFO")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print_status("=" * 65, "INFO")
    print_status(f"Step {STEP_NUM}: TEP Concordance / L1–L3 Independence — Independent κ_gal Recovery", "INFO")
    print_status("=" * 65, "INFO")

    # Load data
    print_status("Loading data...", "INFO")
    df_uncover   = load_uncover()
    df_ceers     = load_ceers()
    df_cosmosweb = load_cosmosweb()

    if df_uncover is None:
        print_status("ERROR: UNCOVER TEP sample not found. Run step_001 and step_002 first.", "ERROR")
        return

    n_ceers = len(df_ceers) if df_ceers is not None else 0
    n_cosmosweb = len(df_cosmosweb) if df_cosmosweb is not None else 0
    print_status(f"  UNCOVER: {len(df_uncover)}, CEERS: {n_ceers}, COSMOS-Web: {n_cosmosweb}", "INFO")

    # Run each observable
    print_status(f"\nScanning κ_gal grid (N={len(KAPPA_GAL_GRID)}, bootstrap N={N_BOOT})...", "INFO")
    observables = []

    def run_observables(bootstrap_executor):
        o1 = obs1_dust_teff_r2(df_uncover, bootstrap_executor)
        observables.append(o1)

        o2 = obs2_agb_threshold_f1(df_uncover, bootstrap_executor)
        observables.append(o2)

        o3 = obs3_ssfr_inversion(df_uncover, bootstrap_executor)
        observables.append(o3)

        o4 = obs4_cross_survey_r2(df_ceers, df_cosmosweb, bootstrap_executor)
        if o4:
            observables.append(o4)

        o5 = obs5_impossible_resolution(df_uncover, df_ceers, df_cosmosweb, bootstrap_executor)
        if o5:
            observables.append(o5)

    if BOOTSTRAP_WORKERS == 1:
        run_observables(None)
    else:
        with ThreadPoolExecutor(max_workers=BOOTSTRAP_WORKERS) as bootstrap_executor:
            run_observables(bootstrap_executor)

    # Concordance statistics
    print_status("\n" + "=" * 65, "INFO")
    print_status("CONCORDANCE STATISTICS", "INFO")
    print_status("=" * 65, "INFO")

    concordance = compute_concordance(observables)

    mean = concordance["kappa_gal_weighted_mean"]
    sigma = concordance["kappa_gal_weighted_sigma"]
    tension = None
    if mean is not None:
        tension = float(abs(mean - EXTERNAL_CEPHEID_KAPPA_GAL)
                        / np.hypot(sigma, EXTERNAL_CEPHEID_KAPPA_GAL_SIGMA))
    benchmark = {"kappa_gal": EXTERNAL_CEPHEID_KAPPA_GAL, "sigma": EXTERNAL_CEPHEID_KAPPA_GAL_SIGMA}
    verdict = (
        "No smooth observable identifies an interior coupling estimate on the tested grid."
        if mean is None else
        f"Exploratory interior summary: {mean:.3e} ± {sigma:.3e} mag. "
        "The contributing estimates share galaxies and SED measurements."
    )
    concordance.update({
        "jwst_recovered_kappa_gal": mean, "jwst_recovered_sigma": sigma,
        "cepheid_tension_sigma": tension, "external_cepheid_tension_sigma": tension,
        "cepheid_reference": benchmark, "external_cepheid_reference": benchmark,
        "verdict": verdict,
    })
    print_status(verdict)

    # Generate figure
    print_status("\nGenerating concordance figure...", "INFO")
    fig_path = FIGURES_PATH / f"figure_{STEP_NUM}_{STEP_NAME}.png"
    generate_figure(observables, concordance, fig_path)

    # Save results
    results = {
        "step": f"step_{STEP_NUM}",
        "name": "Exploratory coupling consistency across overlapping observables",
        "sfr_response_exponent_assumed": SFR_RESPONSE_EXPONENT,
        "note": "The weighted summary assumes independent estimates and is descriptive. Several observables reuse galaxies and SED measurements.",
        "observables": [{k: v for k, v in o.items() if k != "profile"} for o in observables],
        "concordance": concordance,
        "kappa_gal_grid": {"min": float(KAPPA_GAL_GRID[0]), "max": float(KAPPA_GAL_GRID[-1]), "n": len(KAPPA_GAL_GRID)},
    }

    out_file = OUTPUT_PATH / f"step_{STEP_NUM}_{STEP_NAME}.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2, default=safe_json_default)
    print_status(f"\nResults saved to {out_file}", "INFO")

    print_status("\n" + "=" * 65, "INFO")
    headline = f"{concordance['n_informative']} interior smooth profiles out of {len(observables)} checks."
    print_status(headline, "INFO")
    print_status("=" * 65, "INFO")



if __name__ == "__main__":
    main()
