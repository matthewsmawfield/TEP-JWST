#!/usr/bin/env python3
"""
Step 171: Sigma-Based Kinematic Expansion — Mass-Circularity-Breaking TEP Test

This step merges ALL available kinematic datasets (SUSPENSE, Esdaile+Tanaka,
de Graaff, Saldana-Lopez, Danhaive gold) into a single combined sample and
runs sigma-derived (SED-independent) tests that break the photometric
mass-proxy circularity.

Key design choice: R_ML_sigma is computed from sigma ALONE (via the
sigma-Mhalo relation), NOT from Mdyn = 5 sigma^2 R_e / G. This avoids
shared-variable artifacts when correlating with M*/Mdyn excess.

Key tests:
  T1  M*-sigma zero-point evolution: does the M*-sigma residual
      trend with z match the TEP-predicted direction?
  T2  TEP-corrected fundamental plane scatter: does the TEP-corrected M*
      follow a tighter M*-sigma-Re relation?
  T3  Sigma-only R_ML as M* predictor: does log(R_ML_sigma_only)
      add predictive power for M*_obs beyond sigma alone?
  T4  Cross-survey consistency.
  T5  High-z (z>=4) focused subset.
  T6  Sigma-to-depth construction sensitivity: the T1 sign verdict
      depends on the sigma->depth translation, so the predicted
      direction is evaluated under both the adopted virial map and a
      cosmology-free direct depth map.
  T7  LEGA-C DR3 low-redshift anchor (separate stratum, z~0.6-1.0,
      absorption sigma): residual-z trends, sigma-pivot split,
      golden/size-complete/baseline-flexible amplitudes, empirical
      mass-limit selection forward model (inverse-Mills correction),
      free-exponent kernel-shape RSS profile, binned shape check,
      mass-excess channel detectability, EIV reliability, BaStA
      mass-weighted-age decoupling.
  T8  KMOS3D mid-redshift emission anchor (separate stratum,
      z~0.6-2.7, integrated H-alpha widths): residual-z trends,
      pivot split, clean-subset amplitude, kernel-shape profile.
"""
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.logger import print_status
from scripts.utils.rank_stats import bootstrap_partial_rank_ci, partial_rank_correlation
from scripts.utils.tep_model import (
    KAPPA_GAL,
    PHI_REF_0,
    RESPONSE_KERNEL_N_REF,
    compute_ml_response,
    compute_ml_response_from_depth,
    get_potential_depth_from_log_mh,
)

STEP_NUM = 171
STEP_NAME = "sigma_kinematic_expansion"
OUTPUT_PATH = PROJECT_ROOT / "results" / "outputs"
INTERIM_PATH = PROJECT_ROOT / "results" / "interim"

# Data sources
SUSPENSE_JSON = PROJECT_ROOT / "data" / "interim" / "suspense_kinematics_ages.json"
LITERATURE_JSON = PROJECT_ROOT / "data" / "interim" / "literature_kinematic_sample.json"
ADDITIONAL_ABSORPTION_JSON = PROJECT_ROOT / "data" / "interim" / "step_171_additional_absorption_sample.json"
SAME_REGIME_JSON = PROJECT_ROOT / "data" / "interim" / "same_regime_literature_kinematic_sample.json"
DANHAIVE_SUB4_JSON = PROJECT_ROOT / "data" / "interim" / "danhaive_2025_gold_sub4.json"
LEGAC_JSON = PROJECT_ROOT / "data" / "interim" / "legac_dr3_lowz_anchor_sample.json"
KMOS3D_JSON = PROJECT_ROOT / "data" / "interim" / "kmos3d_midz_anchor_sample.json"

partial_rank_correlation = partial(partial_rank_correlation, adjust_dof=True)
N_BOOT = 2000
RNG_SEED = 171

# ---------------------------------------------------------------------------
# Sigma-only halo-mass mapping (no dependence on R_e or Mdyn)
# ---------------------------------------------------------------------------
# We use a simplified sigma-Mhalo relation calibrated from local weak-lensing
# and abundance-matching results (e.g. Zahid+ 2016, Bogdan+ 2015):
#   log(M_h) ~ 5 * log10(sigma / 200 km/s) + 12.5
# This is monotonic in sigma and completely independent of both SED-based M*
# and size-based Mdyn.
SIGMA_REF = 200.0  # km/s
LOG_MH_AT_SIGMA_REF = 12.5
SIGMA_SLOPE = 5.0


def _sigma_to_log_mhalo(sigma_kms, z):
    """Map velocity dispersion to halo mass (sigma-only, no R_e)."""
    sigma = np.asarray(sigma_kms, dtype=float)
    z = np.asarray(z, dtype=float)
    log_mh_ref_z = LOG_MH_AT_SIGMA_REF - 1.5 * np.log10(1 + z)
    return SIGMA_SLOPE * np.log10(np.maximum(sigma, 1.0) / SIGMA_REF) + log_mh_ref_z


# Canonical construction: direct sigma-to-depth endpoint (cosmology-free).
#
# The virial map above carries a -1.5*log10(1+z) drift term — the standard
# matter-era virial scaling M_h ~ sigma^3/H(z) folded into the sigma-M_halo
# normalization. That term presumes expanding-cosmology halo evolution, so
# embedding it in the TEP predictor mixes a standard-cosmology assumption
# into a test that was designed to be cosmology-agnostic. The direct map
# instead uses the corpus-wide environmental endpoint coordinate
# Psi = sigma^2/c^2, the same dimensionless inner-potential coordinate used
# by Papers 11 and 26, and contains no cosmological redshift dependence.
# The canonical reference depth Phi_ref therefore corresponds to
# sigma_ref = sqrt(Phi_ref c^2) = 119.9 km/s. An order-unity structural
# conversion between central dispersion and virial depth remains a
# sensitivity variable, but it is not inserted into the canonical response.
C_KM_S = 299792.458
C_SQUARED_KM_S = C_KM_S ** 2
SIGMA_REF_DEPTH = np.sqrt(PHI_REF_0 * C_SQUARED_KM_S)


def _sigma_to_psi_direct(sigma_kms):
    """Canonical direct endpoint map: Psi = sigma^2/c^2."""
    sigma = np.asarray(sigma_kms, dtype=float)
    return np.maximum(sigma, 1.0) ** 2 / C_SQUARED_KM_S


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def _load_suspense():
    """Load SUSPENSE sample (z~1-3.5, with ages)."""
    if not SUSPENSE_JSON.exists():
        return pd.DataFrame()
    rows = json.loads(SUSPENSE_JSON.read_text())
    df = pd.DataFrame(rows)
    required = {"object_id", "z", "log_Mstar_obs", "log_Mdyn", "sigma_kms"}
    if not required <= set(df.columns):
        return pd.DataFrame()
    df["source_survey"] = "SUSPENSE"
    df["source_paper"] = "Slob et al. 2025"
    return df


def _load_literature():
    """Load the Step 117 calibration objects and independent literature additions."""
    objects = []
    for path in (LITERATURE_JSON, ADDITIONAL_ABSORPTION_JSON):
        if path.exists():
            payload = json.loads(path.read_text())
            objects.extend(payload.get("objects", []) if isinstance(payload, dict) else payload)
    df = pd.DataFrame(objects)
    if len(df) == 0:
        return pd.DataFrame()

    df["source_survey"] = "Literature"
    df["source_paper"] = df.get("source", "Unknown")
    return df


def _load_same_regime():
    """Load the gas kinematic catalog covering z >= 4."""
    if not SAME_REGIME_JSON.exists():
        return pd.DataFrame()
    payload = json.loads(SAME_REGIME_JSON.read_text())
    df = pd.DataFrame(payload.get("objects", []) if isinstance(payload, dict) else payload)
    if not df.empty:
        df["source_survey"] = df["sample_group"]
        df["source_paper"] = df["source"]
    return df


def _load_danhaive_sub4():
    """Load the rest of the Danhaive gold sample from the versioned catalog."""
    if not DANHAIVE_SUB4_JSON.exists():
        return pd.DataFrame()
    df = pd.DataFrame(json.loads(DANHAIVE_SUB4_JSON.read_text())["objects"])
    df["source_survey"] = df["sample_group"]
    df["source_paper"] = df["source"]
    return df


def _load_legac():
    """Load the LEGA-C DR3 low-redshift anchor stratum (kept out of the pooled catalog)."""
    if not LEGAC_JSON.exists():
        return None
    payload = json.loads(LEGAC_JSON.read_text())
    df = pd.DataFrame(payload.get("objects", []))
    if not len(df):
        return None
    # Infer virial effective radius R_e (kpc) from log_Mdyn and sigma_vir_kms
    # (M_dyn = 5 * sigma_vir^2 * R_e / G) so two-branch kinetic screening
    # y_tb(sigma^2 / (R_e * g_t)) applies symmetrically to LEGA-C as to high-z.
    G_KPC_KMS2_MSUN = 4.30091e-6
    if "log_Mdyn" in df.columns and "sigma_vir_kms" in df.columns:
        md = pd.to_numeric(df["log_Mdyn"], errors="coerce")
        sv = pd.to_numeric(df["sigma_vir_kms"], errors="coerce")
        valid_re = md.notna() & (sv > 0)
        df["re_kpc"] = np.nan
        df.loc[valid_re, "re_kpc"] = (10.0 ** md[valid_re]) * G_KPC_KMS2_MSUN / (5.0 * (sv[valid_re] ** 2))
    df["source_survey"] = "LEGA-C"
    df["source_paper"] = "LEGA-C DR3 + BaStA (van der Wel et al. 2021; Gallazzi et al. 2026)"
    df["sigma_type"] = "absorption"
    return df


def _load_kmos3d():
    """Load the KMOS3D mid-redshift emission-anchor stratum (kept out of the pooled catalog)."""
    if not KMOS3D_JSON.exists():
        return None
    payload = json.loads(KMOS3D_JSON.read_text())
    df = pd.DataFrame(payload.get("objects", []))
    if not len(df):
        return None
    df["source_survey"] = "KMOS3D"
    df["source_paper"] = "Wisnioski et al. 2019"
    df["sigma_type"] = "emission"
    return df


# ---------------------------------------------------------------------------
# Sample assembly
# ---------------------------------------------------------------------------

def _build_combined_sample():
    """Merge all kinematic datasets, deduplicate, and prepare for analysis."""
    dfs = []
    sources = {}

    suspense = _load_suspense()
    if len(suspense):
        dfs.append(suspense)
        sources["SUSPENSE (Slob+25)"] = len(suspense)

    literature = _load_literature()
    if len(literature):
        dfs.append(literature)
        sources.update(literature["source_paper"].value_counts().to_dict())

    same_regime = _load_same_regime()
    if len(same_regime):
        dfs.append(same_regime)
        for paper in same_regime["source_paper"].unique():
            sources[str(paper)] = int((same_regime["source_paper"] == paper).sum())

    danhaive_sub4 = _load_danhaive_sub4()
    if len(danhaive_sub4):
        dfs.append(danhaive_sub4)
        key = "Danhaive+25 (z<4 gold)"
        sources[key] = len(danhaive_sub4)

    if not dfs:
        return None, None

    keep_cols = [
        "object_id", "z", "log_Mstar_obs", "log_Mdyn", "log_Mdyn_upper",
        "sigma_kms", "sigma_kms_upper", "re_kpc", "re_kpc_upper", "v_over_sigma0",
        "source_survey", "source_paper",
    ]
    combined = pd.concat(dfs, ignore_index=True).reindex(columns=keep_cols)

    for col in keep_cols[1:-2]:
        combined[col] = pd.to_numeric(combined[col], errors="coerce")
    combined["is_upper_limit_mdyn"] = combined["log_Mdyn"].isna() & combined["log_Mdyn_upper"].notna()
    combined["is_upper_limit_sigma"] = combined["sigma_kms"].isna() & combined["sigma_kms_upper"].notna()

    # Flag sigma measurement type: absorption (stellar dynamics, quiescent)
    # vs emission (gas kinematics, star-forming).  These trace different
    # physical components and may carry systematic offsets at high-z.
    _ABSORPTION_SOURCES = {
        "Slob et al. 2025", "Esdaile et al. 2021", "Tanaka et al. 2019",
        "Carnall et al. 2023", "Ito et al. 2026",
    }
    combined["sigma_type"] = combined["source_paper"].apply(
        lambda p: "absorption" if p in _ABSORPTION_SOURCES else "emission"
    )

    combined["object_id"] = combined["object_id"].astype(str)
    combined = combined.drop_duplicates(subset=["object_id"], keep="first").reset_index(drop=True)

    valid = (
        combined["z"].notna()
        & combined["log_Mstar_obs"].notna()
        & ((combined["sigma_kms"] > 0) | (combined["sigma_kms_upper"] > 0))
        & (combined["z"] > 0)
        & (combined["z"] < 15)
        & (combined["log_Mstar_obs"] > 5)
        & (combined["log_Mstar_obs"] < 13)
    )
    combined = combined[valid].reset_index(drop=True)

    measured = combined["sigma_kms"] > 0
    metadata = {
        "n_total": int(len(combined)),
        "n_measured_sigma": int(measured.sum()),
        "n_upper_limit_sigma": int(combined["is_upper_limit_sigma"].sum()),
        "n_with_mdyn": int((combined["log_Mdyn"].notna() | combined["is_upper_limit_mdyn"]).sum()),
        "n_exact_mdyn": int(combined["log_Mdyn"].notna().sum()),
        "n_upper_limit_mdyn": int(combined["is_upper_limit_mdyn"].sum()),
        "z_min": float(combined["z"].min()),
        "z_max": float(combined["z"].max()),
        "z_median": float(combined["z"].median()),
        "sigma_min_kms": float(combined["sigma_kms"].min()),
        "sigma_max_kms": float(combined["sigma_kms"].max()),
        "sigma_type_counts": {
            "absorption": int((combined["sigma_type"] == "absorption").sum()),
            "emission": int((combined["sigma_type"] == "emission").sum()),
        },
        "source_counts": sources,
        "source_paper_breakdown": {
            str(k): int(v)
            for k, v in combined["source_paper"].value_counts().items()
        },
    }
    return combined, metadata


# ---------------------------------------------------------------------------
# R_ML computations
# ---------------------------------------------------------------------------

def _sps_exponent(z):
    """Use the manuscript catalog convention at the mass correction stage."""
    return np.where(z > 6, 0.5, np.where(z > 4, 0.9, 0.7))


def _compute_ml_response_sigma_only(df):
    """Observable M/L response from sigma alone (no Mdyn, no M*, no R_e).

    Uses the virial sigma->M_halo map and clips to the canonical response
    domain [0.01, 100] used by the self-consistent solver (no clipping is
    triggered at the current sigma range; the bound is applied for
    consistency with the bounded canonical usage).
    """
    sigma = df["sigma_kms"].to_numpy(dtype=float)
    z = df["z"].to_numpy(dtype=float)
    log_mh = _sigma_to_log_mhalo(sigma, z)
    return np.clip(compute_ml_response(log_mh, z), 0.01, 100.0)


def _compute_ml_response_direct_depth(df):
    """Observable M/L response from the cosmology-free sigma->depth map."""
    sigma = df["sigma_kms"].to_numpy(dtype=float)
    z = df["z"].to_numpy(dtype=float)
    psi = _sigma_to_psi_direct(sigma)
    return np.clip(compute_ml_response_from_depth(psi, z), 0.01, 100.0)


G_T_SI = 3.4004641632065783e-10
K_TWO_BRANCH = 16.029941793234737
C1_TWO_BRANCH = K_TWO_BRANCH / np.sqrt(2.0)
KPC_M_SI = 3.0856775814913673e19


def _solve_y_two_branch(q_arr):
    """Exact two-branch kinetic screening response y_tb(q) solving (k/sqrt2) q y^2 + q^2 y^3 = 1."""
    q = np.maximum(np.asarray(q_arr, dtype=float), 1e-30)
    y = np.where(q < 1.0, np.sqrt(1.0 / (C1_TWO_BRANCH * q)), q ** (-2.0 / 3.0))
    for _ in range(14):
        f = C1_TWO_BRANCH * q * (y ** 2) + (q * q) * (y ** 3) - 1.0
        fp = 2.0 * C1_TWO_BRANCH * q * y + 3.0 * (q * q) * (y ** 2)
        y = np.maximum(y - f / fp, 1e-30)
    return y


def _compute_ml_response_two_branch_screened(df):
    """Action-derived two-branch screened TEP scalar depth Psi_TEP = (y_tb(g_N/g_t)/y_ref) * (sigma/c)^2.

    Enforces strict measured-radius completeness (re_kpc finite and > 0); rows lacking
    re_kpc receive NaN rather than an imputed constant 1.5 kpc fallback.

    Why unscreened Psi = sigma^2/c^2 over-predicts compact quiescent cores:
    For massive absorption systems (sigma = 180-387 km/s inside R_e = 0.22-2.4 kpc),
    the internal acceleration g_N = sigma^2 / R_e = (3-26) * g_t >> g_t sits deep inside
    the high-acceleration quadratic screening regime of P_{,X} = k sqrt(xi) + 2 xi,
    whereas omitting y_tb(g_N/g_t) causes exp(K_gal Psi sqrt(1+z)) to explode at sigma = 387 km/s.
    """
    sigma = df["sigma_kms"].to_numpy(dtype=float)
    z = df["z"].to_numpy(dtype=float)
    out = np.full(len(df), np.nan, dtype=float)
    if "re_kpc" not in df.columns:
        return out
    re_col = df["re_kpc"].to_numpy(dtype=float)
    valid = np.isfinite(re_col) & (re_col > 0) & np.isfinite(sigma) & (sigma > 0) & np.isfinite(z)
    if not np.any(valid):
        return out
    q_val = ((np.maximum(sigma[valid], 1.0) * 1e3) ** 2) / (re_col[valid] * KPC_M_SI) / G_T_SI
    y_val = _solve_y_two_branch(q_val)
    q_ref = ((SIGMA_REF_DEPTH * 1e3) ** 2) / (1.5 * KPC_M_SI) / G_T_SI
    y_ref = float(_solve_y_two_branch(q_ref))
    psi_screened = (y_val / y_ref) * _sigma_to_psi_direct(sigma[valid])
    out[valid] = np.clip(compute_ml_response_from_depth(psi_screened, z[valid]), 0.01, 100.0)
    return out


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def _safe_spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 4:
        return None, None, int(mask.sum())
    rho, p = stats.spearmanr(x[mask], y[mask])
    return float(rho), float(p), int(mask.sum())


def _ols_fit(x, y):
    """Return (slope, intercept, r2, residuals) for a simple OLS fit.

    Residuals are stored as (fitted - y), the negative of the conventional
    (y - fitted) definition. All residual-z correlations reported by this
    step therefore carry the opposite sign to the conventional residual;
    T6 reports the conventional sign explicitly.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    xm, ym = x[mask], y[mask]
    if len(xm) < 4:
        return None, None, None, np.full(len(x), np.nan)
    A = np.column_stack([xm, np.ones(len(xm))])
    beta, residuals, _, _ = np.linalg.lstsq(A, ym, rcond=None)
    fitted = A @ beta
    ss_res = float(np.sum((ym - fitted) ** 2))
    ss_tot = float(np.sum((ym - np.mean(ym)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    full_resid = np.full(len(x), np.nan)
    full_resid[mask] = fitted - ym
    return float(beta[0]), float(beta[1]), float(r2), full_resid


def _ols_fit_2d(x1, x2, y):
    """OLS: y = a*x1 + b*x2 + c.  Returns (a, b, c, r2, residuals)."""
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x1) & np.isfinite(x2) & np.isfinite(y)
    if int(mask.sum()) < 6:
        return None, None, None, None, np.full(len(y), np.nan)
    A = np.column_stack([x1[mask], x2[mask], np.ones(int(mask.sum()))])
    beta, _, _, _ = np.linalg.lstsq(A, y[mask], rcond=None)
    fitted = A @ beta
    ss_res = float(np.sum((y[mask] - fitted) ** 2))
    ss_tot = float(np.sum((y[mask] - np.mean(y[mask])) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    full_resid = np.full(len(y), np.nan)
    full_resid[mask] = fitted - y[mask]
    return float(beta[0]), float(beta[1]), float(beta[2]), float(r2), full_resid


# ---------------------------------------------------------------------------
# Test T1: M*-sigma zero-point evolution
# ---------------------------------------------------------------------------

def _test_mstar_sigma_evolution(df):
    """Compare observed and corrected residuals using the canonical direct depth proxy."""
    log_sigma = np.log10(df["sigma_kms"].to_numpy(dtype=float))
    log_mstar = df["log_Mstar_obs"].to_numpy(dtype=float)
    z = df["z"].to_numpy(dtype=float)
    gamma_t = df["ml_response_direct_depth"].to_numpy(dtype=float)

    # Fit M*-sigma relation (observed)
    slope_obs, intercept_obs, r2_obs, resid_obs = _ols_fit(log_sigma, log_mstar)

    # Corrected M*
    tep_correction = _sps_exponent(z) * np.log10(gamma_t)
    log_mstar_corr = log_mstar - tep_correction
    slope_corr, intercept_corr, r2_corr, resid_corr = _ols_fit(log_sigma, log_mstar_corr)

    # Residual-z partial correlation (controlling for sigma to avoid mass-z selection)
    rho_resid_z_obs, p_resid_z_obs, n_obs = partial_rank_correlation(z, resid_obs, log_sigma)
    rho_resid_z_corr, p_resid_z_corr, n_corr = partial_rank_correlation(z, resid_corr, log_sigma)
    ci_obs = bootstrap_partial_rank_ci(z, resid_obs, log_sigma, n_boot=N_BOOT, seed=RNG_SEED)
    ci_corr = bootstrap_partial_rank_ci(z, resid_corr, log_sigma, n_boot=N_BOOT, seed=RNG_SEED)

    # Scatter comparison
    std_resid_obs = float(np.nanstd(resid_obs, ddof=1))
    std_resid_corr = float(np.nanstd(resid_corr, ddof=1))

    z_trend_improved = bool(abs(rho_resid_z_corr) < abs(rho_resid_z_obs))
    scatter_improved = bool(std_resid_corr < std_resid_obs)

    tb_closure = None
    if "ml_response_two_branch_screened" in df.columns:
        gamma_tb = df["ml_response_two_branch_screened"].to_numpy(dtype=float)
        tb_ok = np.isfinite(gamma_tb) & (gamma_tb > 0)
        if int(tb_ok.sum()) >= 6:
            z_tb = z[tb_ok]
            ls_tb = log_sigma[tb_ok]
            lm_tb = log_mstar[tb_ok]
            _, _, r2_obs_tb, resid_obs_tb = _ols_fit(ls_tb, lm_tb)
            rho_obs_tb, p_obs_tb, _ = partial_rank_correlation(z_tb, resid_obs_tb, ls_tb)
            std_obs_tb = float(np.nanstd(resid_obs_tb, ddof=1))

            tep_corr_tb = _sps_exponent(z_tb) * np.log10(gamma_tb[tb_ok])
            log_mstar_tb = lm_tb - tep_corr_tb
            sl_tb, ic_tb, r2_tb, resid_tb = _ols_fit(ls_tb, log_mstar_tb)
            rho_tb, p_tb, _ = partial_rank_correlation(z_tb, resid_tb, ls_tb)
            std_tb = float(np.nanstd(resid_tb, ddof=1))
            tb_closure = {
                "n": int(tb_ok.sum()),
                "n_excluded_missing_re": int((~tb_ok).sum()),
                "imputation_policy": "strict_re_complete_only_no_1p5kpc_fallback",
                "observed_r2": r2_obs_tb,
                "observed_std_residual_dex": std_obs_tb,
                "observed_partial_rho_resid_z_given_sigma": float(rho_obs_tb),
                "observed_p_resid_z": float(p_obs_tb),
                "slope": sl_tb,
                "intercept": ic_tb,
                "r2": r2_tb,
                "std_residual_dex": std_tb,
                "partial_rho_resid_z_given_sigma": float(rho_tb),
                "p_resid_z": float(p_tb),
                "z_trend_improved": bool(abs(rho_tb) < abs(rho_obs_tb)),
                "scatter_improved": bool(std_tb < std_obs_tb),
                "scatter_change_fraction": float(1.0 - std_tb / std_obs_tb) if std_obs_tb > 0 else 0.0,
            }

    out_t1 = {
        "n": int(len(df)),
        "description": (
            "M*-sigma residual evolution under the direct depth proxy and canonical response. "
            "Residuals use fitted minus observed mass. See T6 for other constructions."
        ),
        "observed_mstar_sigma_fit": {
            "slope": slope_obs,
            "intercept": intercept_obs,
            "r2": r2_obs,
            "std_residual_dex": std_resid_obs,
        },
        "corrected_mstar_sigma_fit": {
            "slope": slope_corr,
            "intercept": intercept_corr,
            "r2": r2_corr,
            "std_residual_dex": std_resid_corr,
        },
        "observed_residual_z_trend": {
            "partial_rho_resid_z_given_sigma": float(rho_resid_z_obs),
            "p": float(p_resid_z_obs),
            "n": int(n_obs),
            "ci_95": [float(ci_obs[0]), float(ci_obs[1])],
        },
        "corrected_residual_z_trend": {
            "partial_rho_resid_z_given_sigma": float(rho_resid_z_corr),
            "p": float(p_resid_z_corr),
            "n": int(n_corr),
            "ci_95": [float(ci_corr[0]), float(ci_corr[1])],
        },
        "z_trend_improved": z_trend_improved,
        "scatter_improved": scatter_improved,
        "scatter_change_fraction": float(1.0 - std_resid_corr / std_resid_obs) if std_resid_obs > 0 else 0.0,
        "mean_tep_correction_dex": float(np.nanmean(tep_correction)),
    }
    if tb_closure is not None:
        out_t1["two_branch_screened_depth_closure"] = tb_closure
    return out_t1


# ---------------------------------------------------------------------------
# Test T2: TEP-corrected fundamental-plane scatter
# ---------------------------------------------------------------------------

def _test_fundamental_plane(df):
    """
    T2 — Does TEP correction tighten the fundamental plane?

    Fit log(M*) = a * log(sigma) + b * log(R_e) + c.
    Compare R^2 and scatter for observed vs TEP-corrected M*.
    """
    has_re = df["re_kpc"].notna() & (df["re_kpc"] > 0)
    sub = df[has_re].copy().reset_index(drop=True)
    if len(sub) < 10:
        return {"n": int(len(sub)), "note": "too few objects with R_e"}

    log_sigma = np.log10(sub["sigma_kms"].to_numpy(dtype=float))
    log_re = np.log10(sub["re_kpc"].to_numpy(dtype=float))
    log_mstar = sub["log_Mstar_obs"].to_numpy(dtype=float)
    gamma_t = sub["ml_response_direct_depth"].to_numpy(dtype=float)
    z = sub["z"].to_numpy(dtype=float)
    tep_correction = _sps_exponent(z) * np.log10(gamma_t)
    log_mstar_corr = log_mstar - tep_correction

    a_obs, b_obs, c_obs, r2_obs, resid_obs = _ols_fit_2d(log_sigma, log_re, log_mstar)
    a_corr, b_corr, c_corr, r2_corr, resid_corr = _ols_fit_2d(log_sigma, log_re, log_mstar_corr)

    std_obs = float(np.nanstd(resid_obs, ddof=1))
    std_corr = float(np.nanstd(resid_corr, ddof=1))

    # Residual-z trend
    controls = np.column_stack([log_sigma, log_re])
    rho_obs, p_obs, n_obs = partial_rank_correlation(z, resid_obs, controls)
    rho_corr, p_corr, n_corr = partial_rank_correlation(z, resid_corr, controls)

    return {
        "n": int(len(sub)),
        "description": "Fundamental plane scatter comparison (observed vs TEP-corrected M*).",
        "observed_fp": {
            "coeff_log_sigma": a_obs, "coeff_log_re": b_obs, "intercept": c_obs,
            "r2": r2_obs, "std_residual_dex": std_obs,
        },
        "corrected_fp": {
            "coeff_log_sigma": a_corr, "coeff_log_re": b_corr, "intercept": c_corr,
            "r2": r2_corr, "std_residual_dex": std_corr,
        },
        "r2_improved": bool(r2_corr is not None and r2_obs is not None and r2_corr > r2_obs),
        "scatter_improved": bool(std_corr < std_obs),
        "scatter_change_fraction": float(1.0 - std_corr / std_obs) if std_obs > 0 else 0.0,
        "observed_resid_z_trend": {"partial_rho": float(rho_obs), "p": float(p_obs), "n": int(n_obs)},
        "corrected_resid_z_trend": {"partial_rho": float(rho_corr), "p": float(p_corr), "n": int(n_corr)},
        "z_trend_improved": bool(abs(rho_corr) < abs(rho_obs)),
    }


# ---------------------------------------------------------------------------
# Test T3: R_ML adds predictive power for M* beyond sigma alone
# ---------------------------------------------------------------------------

def _test_gamma_sigma_only_prediction(df):
    """Compare the direct response to raw dispersion and the fixed mass correction."""
    y = df["log_Mstar_obs"].to_numpy(dtype=float)
    log_sigma = np.log10(df["sigma_kms"].to_numpy(dtype=float))
    z = df["z"].to_numpy(dtype=float)
    log_response = np.log10(df["ml_response_direct_depth"].to_numpy(dtype=float))
    controls = np.column_stack([log_sigma, z])
    rho, p, n = partial_rank_correlation(log_response, y, controls)
    ci = bootstrap_partial_rank_ci(log_response, y, controls, n_boot=N_BOOT, seed=RNG_SEED)
    comparisons = {}
    masks = {
        "pooled": np.ones(len(df), dtype=bool),
        "absorption": df["sigma_type"].eq("absorption").to_numpy(),
        "emission": df["sigma_type"].eq("emission").to_numpy(),
    }
    correction = _sps_exponent(z) * log_response
    has_tb = "ml_response_two_branch_screened" in df.columns
    correction_tb = (
        _sps_exponent(z) * np.log10(df["ml_response_two_branch_screened"].to_numpy(dtype=float))
        if has_tb else None
    )
    for name, mask in masks.items():
        if mask.sum() < 6:
            continue
        raw_rho, raw_p, n_group = partial_rank_correlation(log_sigma[mask], y[mask], z[mask])
        dir_rho, dir_p, _ = partial_rank_correlation(log_response[mask], y[mask], z[mask])
        incremental_rho, incremental_p, _ = partial_rank_correlation(
            log_response[mask], y[mask], controls[mask]
        )
        comparisons[name] = {
            "n": n_group,
            "rho_sigma_given_z": raw_rho, "p_sigma_given_z": raw_p,
            "rho_direct_given_z": dir_rho, "p_direct_given_z": dir_p,
            "rho_direct_given_sigma_z": incremental_rho, "p_direct_given_sigma_z": incremental_p,
            "fixed_correction_test": _test_fixed_correction(controls[mask], y[mask], correction[mask]),
        }
        if correction_tb is not None:
            tb_mask = mask & np.isfinite(correction_tb)
            if int(tb_mask.sum()) >= 6:
                tb_fit = _test_fixed_correction(
                    controls[tb_mask], y[tb_mask], correction_tb[tb_mask]
                )
                tb_fit["n"] = int(tb_mask.sum())
                tb_fit["n_excluded_missing_re"] = int((mask & ~tb_mask).sum())
                tb_fit["imputation_policy"] = "strict_re_complete_only_no_1p5kpc_fallback"
                comparisons[name]["two_branch_screened_fixed_correction_test"] = tb_fit

    # Quality strata parallel to the LEGA-C anchor lesson: the response is a
    # mass-inference bias most visible where the kinematic measurement is
    # cleanest.  Report the fixed-correction amplitude on the structurally
    # complete subset (measured R_e) and on dispersion-dominated emission
    # systems (v_rot/sigma_0 <= 1, where sigma is the primary kinematic
    # amplitude rather than a small resolved-rotation residual).
    quality_strata = {}
    re_complete = df["re_kpc"].to_numpy(dtype=float)
    re_ok = np.isfinite(re_complete) & (re_complete > 0)
    vos = df["v_over_sigma0"].to_numpy(dtype=float) if "v_over_sigma0" in df else np.full(len(df), np.nan)
    emission = df["sigma_type"].eq("emission").to_numpy()
    for name, mask in (
        ("re_complete", re_ok),
        ("re_missing", ~re_ok),
        ("emission_dispersion_dominated", emission & np.isfinite(vos) & (vos <= 1.0)),
    ):
        if mask.sum() < 6:
            quality_strata[name] = {"n": int(mask.sum()), "status": "insufficient_n"}
            continue
        quality_strata[name] = {
            "n": int(mask.sum()),
            "fixed_correction_test": _test_fixed_correction(
                controls[mask], y[mask], correction[mask]),
        }

    survey_controls = pd.get_dummies(df["source_paper"], drop_first=True).to_numpy(dtype=float)
    survey_z = np.column_stack([z, survey_controls])
    survey_controls = np.column_stack([controls, survey_controls])
    survey_rho, survey_p, _ = partial_rank_correlation(log_response, y, survey_z)
    survey_inc_rho, survey_inc_p, _ = partial_rank_correlation(log_response, y, survey_controls)

    # Non-additive cross-term amplitude (see T7): sigma^2 x sqrt(1+z) is the
    # only correction component an additive baseline cannot absorb.  The
    # pooled catalog spans z = 1.2-7.6, the widest sqrt(1+z) lever of any
    # stratum (factor ~2).
    z_interaction = _z_interaction_amplitude(
        df["sigma_kms"].to_numpy(dtype=float), z, y,
        (("all", np.ones(len(z), dtype=bool)),
         ("z_gt_3", z > 3.0),
         ("z_gt_4", z > 4.0)),
    )

    # Mass-excess channel on the exact-dynamical-mass subset: the TEP
    # correction predicts log(M*/M_dyn) tracks 0.7 log10 R(sigma, z).  This
    # is the one pooled observable with a fully dynamical predictor.
    mass_excess = {}
    _me = df["log_Mdyn"].notna() & df["sigma_kms"].notna()
    _me_idx = np.where(_me.to_numpy())[0] if hasattr(_me, "to_numpy") else np.where(_me)[0]
    if len(_me_idx) >= 6:
        _sig = df["sigma_kms"].to_numpy(dtype=float)[_me_idx]
        _zz = z[_me_idx]
        _exc = (df["log_Mstar_obs"].to_numpy(dtype=float)[_me_idx]
                - df["log_Mdyn"].to_numpy(dtype=float)[_me_idx])
        _pred = correction[_me_idx]
        _ls = np.log10(_sig)
        _rho, _pp, _nn = partial_rank_correlation(_pred, _exc, _zz)
        _rho_c, _pp_c, _ = partial_rank_correlation(
            _pred, _exc, np.column_stack([_ls, _zz]))
        mass_excess = {
            "n": int(len(_me_idx)),
            "z_min": float(np.min(_zz)), "z_max": float(np.max(_zz)),
            "predicted_spread_dex": float(np.std(_pred)),
            "raw_spearman_excess_pred": partial_rank_correlation(
                _pred, _exc, np.zeros((len(_me_idx), 1)))[0],
            "partial_rho_given_z": _rho, "p_given_z": _pp,
            "partial_rho_given_sigma_z": _rho_c, "p_given_sigma_z": _pp_c,
            "amplitude_linear_baseline": _test_fixed_correction(
                np.column_stack([_ls, _zz]), _exc, _pred).get("amplitude"),
            "amplitude_linear_baseline_95_ci": _test_fixed_correction(
                np.column_stack([_ls, _zz]), _exc, _pred).get("amplitude_95_ci"),
            "amplitude_quadratic_baseline": _test_fixed_correction(
                np.column_stack([_ls, _ls ** 2, _zz]), _exc, _pred).get("amplitude"),
            "note": (
                "Raw excess-pred correlation is largely the shared depth "
                "dependence; the discriminating content is the partial "
                "correlation and the flexible-baseline amplitude."
            ),
        }

    return {
        "n": n,
        "description": (
            "Direct response versus raw dispersion and a conventional log(sigma)+z baseline. "
            "The joint rank control retains only nonlinear response variation and has low power."
        ),
        "partial_rho_gamma_mstar_given_sigma_z": rho,
        "p_partial_gamma_mstar_given_sigma_z": p,
        "ci_95_partial_gamma_mstar_given_sigma_z": ci.tolist(),
        "by_tracer": comparisons,
        "quality_strata": quality_strata,
        "z_interaction_amplitude": z_interaction,
        "mass_excess_channel": mass_excess,
        "survey_offset_sensitivity": {
            "rho_direct_given_z_survey": survey_rho, "p_direct_given_z_survey": survey_p,
            "rho_direct_given_sigma_z_survey": survey_inc_rho,
            "p_direct_given_sigma_z_survey": survey_inc_p,
        },
    }


def _test_fixed_correction(controls, observed_mass, correction):
    """Fit an amplitude diagnostic and compare fixed predictions on held-out objects."""
    baseline = np.column_stack([np.ones(len(observed_mass)), controls])
    design = np.column_stack([baseline, correction])
    fit, _, rank, _ = np.linalg.lstsq(design, observed_mass, rcond=None)
    if rank != design.shape[1] or len(observed_mass) <= rank:
        return {"status": "amplitude_not_identified"}
    dof = len(observed_mass) - rank
    residual = observed_mass - design @ fit
    covariance = np.linalg.pinv(design)
    se = np.sqrt(np.sum(residual**2) / dof * np.sum(covariance[-1]**2))
    width = stats.t.ppf(0.975, dof) * se
    rmse = {}
    for label, offset in {"baseline": np.zeros_like(correction), "fixed_tep": correction}.items():
        errors = []
        for i in range(len(observed_mass)):
            use = np.arange(len(observed_mass)) != i
            coeff = np.linalg.lstsq(baseline[use], (observed_mass - offset)[use], rcond=None)[0]
            errors.append(observed_mass[i] - offset[i] - baseline[i] @ coeff)
        rmse[label] = float(np.sqrt(np.mean(np.square(errors))))
    amp = float(fit[-1])
    amp_ci = [float(fit[-1] - width), float(fit[-1] + width)]
    return {
        "amplitude": amp,
        "amplitude_95_ci": amp_ci,
        # Because the fixed correction is linear in KAPPA_GAL, the fitted
        # amplitude is simultaneously a coefficient-fixed recovery of the
        # magnitude-sector normalization in this channel.  This is not a
        # correlation-only diagnostic and therefore avoids the scale
        # invariance that invalidates Step 101.
        "effective_kappa_gal_mag": amp * KAPPA_GAL,
        "effective_kappa_gal_mag_95_ci": [amp_ci[0] * KAPPA_GAL, amp_ci[1] * KAPPA_GAL],
        "leave_one_object_out_rmse_dex": rmse,
    }


def _z_interaction_amplitude(sigma, z, log_mstar, masks):
    """Fit the amplitude of the non-additive sigma^2 x sqrt(1+z) cross term.

    The fixed correction decomposes as an additive piece f(sigma)+g(z) — which
    any flexible baseline absorbs — plus the interaction
    _sps_exponent(z) * K_log10 * psi(sigma) * (sqrt(1+z) - mean(sqrt(1+z))).
    This cross term is orthogonal to additive mass-dispersion baselines by
    construction, so its amplitude a is identified where the plain correction
    amplitude is not.  Canonical value a = 1.  The term is first residualized
    against [1, log sigma, (log sigma)^2, z] so that only variation beyond the
    additive model is fitted.
    """
    out = {}
    _k_log = KAPPA_GAL / (2.5 * RESPONSE_KERNEL_N_REF)
    _psi = _sigma_to_psi_direct(sigma)
    log_sigma = np.log10(np.maximum(sigma, 1.0))
    for name, mk in masks:
        mk = np.asarray(mk, dtype=bool)
        if int(mk.sum()) < 30:
            continue
        _sq = np.sqrt(1.0 + z[mk])
        inter = _sps_exponent(z[mk]) * _k_log * _psi[mk] * (_sq - _sq.mean())
        Xb = np.column_stack(
            [np.ones(int(mk.sum())), log_sigma[mk], log_sigma[mk] ** 2, z[mk]]
        )
        bi, _, _, _ = np.linalg.lstsq(Xb, inter, rcond=None)
        io = inter - Xb @ bi
        if io.var() <= 0:
            continue
        by, _, _, _ = np.linalg.lstsq(Xb, log_mstar[mk], rcond=None)
        yo = log_mstar[mk] - Xb @ by
        a = float((io * yo).sum() / (io ** 2).sum())
        resid = yo - a * io
        dof = int(mk.sum()) - Xb.shape[1] - 1
        se = float(np.sqrt(max((resid ** 2).sum() / dof, 0.0) / (io ** 2).sum()))
        width = float(stats.t.ppf(0.975, dof) * se)
        out[name] = {
            "n": int(mk.sum()),
            "amplitude": a,
            "amplitude_se": se,
            "amplitude_95_ci": [a - width, a + width],
            "canonical_amplitude": 1.0,
            "interaction_orthogonal_variance_fraction": float(io.var() / inter.var()),
            "note": (
                "Only the sigma^2 x sqrt(1+z) cross term is fitted; additive "
                "mass-dispersion baselines cannot absorb this component."
            ),
        }
    return out


# ---------------------------------------------------------------------------
# Test T4: Cross-survey consistency
# ---------------------------------------------------------------------------

def _test_cross_survey(df):
    """
    T4 — Per-survey M*-sigma residual vs z trend.
    """
    log_sigma = np.log10(df["sigma_kms"].to_numpy(dtype=float))
    log_mstar = df["log_Mstar_obs"].to_numpy(dtype=float)
    z = df["z"].to_numpy(dtype=float)
    gamma_t = df["ml_response_direct_depth"].to_numpy(dtype=float)
    log_gamma = np.log10(np.maximum(gamma_t, 0.01))

    results = {}
    papers = df["source_paper"].unique()
    for paper in sorted(papers):
        mask = (df["source_paper"] == paper).to_numpy()
        n_paper = int(mask.sum())
        if n_paper < 6:
            results[str(paper)] = {"n": n_paper, "note": "too few objects for 2-control partial"}
            continue
        # Test: rho(M*-sigma residual, z | sigma) per-survey
        _, _, _, resid_obs = _ols_fit(log_sigma[mask], log_mstar[mask])
        rho, p, n = partial_rank_correlation(z[mask], resid_obs, log_sigma[mask])
        # Also: rho(R_ML, M* | sigma, z) per-survey
        controls_sub = np.column_stack([log_sigma[mask], z[mask]])
        rho_g, p_g, n_g = partial_rank_correlation(log_gamma[mask], log_mstar[mask], controls_sub)
        results[str(paper)] = {
            "n": n_paper,
            "partial_rho_resid_z_given_sigma": float(rho),
            "p_resid_z": float(p),
            "partial_rho_gamma_mstar_given_sigma_z": float(rho_g),
            "p_gamma_mstar": float(p_g),
        }

    n_surveys = sum(1 for v in results.values() if v.get("partial_rho_resid_z_given_sigma") is not None)
    n_positive = sum(
        1 for v in results.values()
        if v.get("partial_rho_resid_z_given_sigma") is not None
        and v["partial_rho_resid_z_given_sigma"] > 0
    )
    return {
        "description": "Per-survey M*-sigma residual vs z trend and R_ML prediction test.",
        "n_surveys_tested": n_surveys,
        "n_surveys_positive_resid_z": n_positive,
        "per_survey": results,
    }


# ---------------------------------------------------------------------------
# Test T5: High-z subset
# ---------------------------------------------------------------------------

def _test_highz_subset(df, z_min=4.0):
    """
    T5 — Restrict to z >= z_min and repeat T1 + T3 core tests.
    """
    highz = df[df["z"] >= z_min].copy().reset_index(drop=True)
    if len(highz) < 6:
        return {"n": int(len(highz)), "z_min": z_min, "note": "insufficient objects"}

    log_sigma = np.log10(highz["sigma_kms"].to_numpy(dtype=float))
    log_mstar = highz["log_Mstar_obs"].to_numpy(dtype=float)
    z = highz["z"].to_numpy(dtype=float)
    gamma_t = highz["ml_response_direct_depth"].to_numpy(dtype=float)
    log_gamma = np.log10(np.maximum(gamma_t, 0.01))

    # T1 core: M*-sigma residual vs z
    _, _, _, resid_obs = _ols_fit(log_sigma, log_mstar)
    rho_resid, p_resid, n_resid = partial_rank_correlation(z, resid_obs, log_sigma)
    ci_resid = bootstrap_partial_rank_ci(z, resid_obs, log_sigma, n_boot=N_BOOT, seed=RNG_SEED)

    # T3 core: R_ML adds power for M* beyond sigma + z
    controls = np.column_stack([log_sigma, z])
    rho_g, p_g, n_g = partial_rank_correlation(log_gamma, log_mstar, controls)
    ci_g = bootstrap_partial_rank_ci(log_gamma, log_mstar, controls, n_boot=N_BOOT, seed=RNG_SEED)

    return {
        "n": int(len(highz)),
        "z_min": z_min,
        "partial_rho_resid_z_given_sigma": float(rho_resid),
        "p_resid_z": float(p_resid),
        "ci_95_resid_z": [float(ci_resid[0]), float(ci_resid[1])],
        "partial_rho_gamma_mstar_given_sigma_z": float(rho_g),
        "p_gamma_mstar": float(p_g),
        "ci_95_gamma_mstar": [float(ci_g[0]), float(ci_g[1])],
    }


# ---------------------------------------------------------------------------
# Test T6: Sigma-to-depth construction sensitivity
# ---------------------------------------------------------------------------

def _test_construction_sensitivity(df):
    """
    T6 — Compare the TEP-predicted residual-z direction under the two
    sigma->depth constructions.

    The conventional residual (y - fit) carries the mass offset
    n_ML * log10(R_ML), so the predicted direction of its z-trend at fixed
    sigma is sign of partial rho(n_ML*log10 R_ML, z | sigma).  That
    prediction depends on the sigma->depth translation:

      virial map:  sigma -> M_halo with a -1.5*log10(1+z) drift
                   (expanding-cosmology virial scaling).  At fixed sigma the
                   predicted conventional residual-z trend is negative.
      direct map:  sigma -> Psi ~ sigma^2, cosmology-free.  The predicted
                   sign flips at sigma_ref_depth (Psi = Psi_ref): positive
                   for deep potentials, negative for shallow ones.

    For each subsample the observed conventional residual-z partial is
    compared with both predicted directions, and the TEP-corrected residual
    trend is recomputed under each map.  Residuals here are reported in the
    conventional (y - fit) convention — opposite in sign to the stored T1
    values.
    """
    log_sigma = np.log10(df["sigma_kms"].to_numpy(dtype=float))
    log_mstar = df["log_Mstar_obs"].to_numpy(dtype=float)
    z = df["z"].to_numpy(dtype=float)
    r_vir = df["ml_response_sigma_only"].to_numpy(dtype=float)
    r_dir = df["ml_response_direct_depth"].to_numpy(dtype=float)
    lg_vir = np.log10(np.maximum(r_vir, 0.01))
    lg_dir = np.log10(np.maximum(r_dir, 0.01))
    # z=0-anchored direct depth: Psi(sigma)*sqrt(1+z) - Psi_ref(z_ref=0),
    # holding the local z=0 reference at sqrt(1+z_ref) = 1 rather than
    # multiplying Psi_ref by the high-z target's sqrt(1+z):
    psi_dir_arr = _sigma_to_psi_direct(df["sigma_kms"].to_numpy(dtype=float))
    k_log10 = KAPPA_GAL / (2.5 * RESPONSE_KERNEL_N_REF)
    lg_z0_anc = np.clip(k_log10 * (psi_dir_arr * np.sqrt(1.0 + z) - PHI_REF_0), -2, 2)
    n_sps = _sps_exponent(z)

    masks = {
        "pooled": np.ones(len(df), dtype=bool),
        "absorption": (df["sigma_type"] == "absorption").to_numpy(),
        "emission": (df["sigma_type"] == "emission").to_numpy(),
        "z_ge_4": (df["z"] >= 4.0).to_numpy(),
    }
    for paper in sorted(df["source_paper"].unique()):
        masks[f"survey::{paper}"] = (df["source_paper"] == paper).to_numpy()

    subsamples = {}
    for name, mask in masks.items():
        n = int(mask.sum())
        if n < 6:
            subsamples[name] = {"n": n, "note": "insufficient_n"}
            continue
        resid_conv = -_ols_fit(log_sigma[mask], log_mstar[mask])[3]
        obs_rho, obs_p, _ = partial_rank_correlation(z[mask], resid_conv, log_sigma[mask])
        x = log_sigma[mask]
        group_z = z[mask]
        mass = log_mstar[mask]
        legacy = (n_sps * lg_vir)[mask]
        direct = (n_sps * lg_dir)[mask]
        anchored = (n_sps * lg_z0_anc)[mask]
        pred_vir, _, _ = partial_rank_correlation(group_z, -_ols_fit(x, legacy)[3], x)
        pred_dir, _, _ = partial_rank_correlation(group_z, -_ols_fit(x, direct)[3], x)
        pred_z0, _, _ = partial_rank_correlation(group_z, -_ols_fit(x, anchored)[3], x)
        # Corrected conventional residual under each map
        corr_vir = -_ols_fit(x, mass - legacy)[3]
        corr_dir = -_ols_fit(x, mass - direct)[3]
        corr_z0 = -_ols_fit(x, mass - anchored)[3]
        rho_corr_vir, _, _ = partial_rank_correlation(
            z[mask], corr_vir, log_sigma[mask])
        rho_corr_dir, _, _ = partial_rank_correlation(
            z[mask], corr_dir, log_sigma[mask])
        rho_corr_z0, _, _ = partial_rank_correlation(
            z[mask], corr_z0, log_sigma[mask])
        subsamples[name] = {
            "n": n,
            "observed_resid_z_rho_conventional": float(obs_rho),
            "observed_resid_z_p": float(obs_p),
            "predicted_resid_z_rho_virial_map": float(pred_vir),
            "predicted_resid_z_rho_direct_map": float(pred_dir),
            "predicted_resid_z_rho_z0_anchored_direct_map": float(pred_z0),
            "corrected_resid_z_rho_virial_map": float(rho_corr_vir),
            "corrected_resid_z_rho_direct_map": float(rho_corr_dir),
            "corrected_resid_z_rho_z0_anchored_direct_map": float(rho_corr_z0),
            "sign_agrees_virial_map": bool(np.sign(pred_vir) == np.sign(obs_rho)),
            "sign_agrees_direct_map": bool(np.sign(pred_dir) == np.sign(obs_rho)),
            "sign_agrees_z0_anchored_direct_map": bool(np.sign(pred_z0) == np.sign(obs_rho)),
            "attenuated_under_z0_anchored_direct_map": bool(abs(rho_corr_z0) < abs(obs_rho)),
        }
        if name == "absorption":
            rng = np.random.default_rng(RNG_SEED)
            reductions = []
            for index in rng.integers(n, size=(N_BOOT, n)):
                sample_x, sample_z, sample_mass = x[index], group_z[index], mass[index]
                before = -_ols_fit(sample_x, sample_mass)[3]
                after = -_ols_fit(sample_x, sample_mass - direct[index])[3]
                r0, _, _ = partial_rank_correlation(sample_z, before, sample_x)
                r1, _, _ = partial_rank_correlation(sample_z, after, sample_x)
                if np.isfinite(r0) and np.isfinite(r1):
                    reductions.append(abs(r0) - abs(r1))
            if reductions:
                subsamples[name]["direct_absolute_trend_reduction_ci_95"] = np.percentile(
                    reductions, [2.5, 97.5]
                ).tolist()

    def _agreement(key):
        rows = [
            v for k, v in subsamples.items()
            if k.startswith("survey::") and key in v
        ]
        return {
            "n_tested": len(rows),
            "n_agree": sum(1 for v in rows if v[key]),
            "n_significant": sum(
                1 for v in rows if v["observed_resid_z_p"] < 0.05),
        }

    survey_summary = {
        "virial_map": _agreement("sign_agrees_virial_map"),
        "direct_map": _agreement("sign_agrees_direct_map"),
        "z0_anchored_direct_map": _agreement("sign_agrees_z0_anchored_direct_map"),
    }
    return {
        "description": (
            "Construction sensitivity of the T1 sign verdict. All residual-z "
            "correlations use the conventional (y - fit) convention, opposite "
            "to the stored T1 values. The virial map embeds a (1+z)^-1.5 "
            "expanding-cosmology halo-normalization drift and predicts a "
            "negative conventional trend at fixed sigma; the cosmology-free "
            "direct depth map predicts a sign split at sigma_ref_depth "
            "= {:.0f} km/s.".format(SIGMA_REF_DEPTH)
        ),
        "sigma_ref_depth_kms": float(SIGMA_REF_DEPTH),
        "residual_convention": "conventional (y - fit); stored T1 values are negated",
        "subsamples": subsamples,
        "per_survey_sign_agreement": survey_summary,
    }


# ---------------------------------------------------------------------------
# Test T7: Low-redshift anchor (LEGA-C DR3)
# ---------------------------------------------------------------------------

def _test_lowz_anchor(legac, highz):
    """
    T7 — Low-redshift anchor on LEGA-C DR3 (z ~ 0.6-1.0, kept out of the
    pooled high-z catalog).

    The canonical kernel attenuates R_ML toward low z through sqrt(1+z) but
    does not remove it.  LEGA-C anchors the same sigma->Psi map at the low-z
    end: the benchmark amplitude should transfer at fixed kappa_gal, and the
    age-response decoupling seen in SUSPENSE (Step 170) should reproduce on
    BaStA mass-weighted ages at ~190x the sample size.  Residual-z trends are
    reported in the conventional (y - fit) convention, matching the T6
    conventional-sign reporting; _ols_fit residuals are negated accordingly.
    """
    log_sigma = np.log10(legac["sigma_kms"].to_numpy(dtype=float))
    log_mstar = legac["log_Mstar_obs"].to_numpy(dtype=float)
    z = legac["z"].to_numpy(dtype=float)
    log_resp = np.log10(legac["ml_response_direct_depth"].to_numpy(dtype=float))
    correction = _sps_exponent(z) * log_resp

    rho_ms, p_ms, n_ms = partial_rank_correlation(log_sigma, log_mstar, z)
    resid = -_ols_fit(log_sigma, log_mstar)[3]
    rho_r, p_r, _ = partial_rank_correlation(z, resid, log_sigma)
    ci_r = bootstrap_partial_rank_ci(z, resid, log_sigma, n_boot=N_BOOT, seed=RNG_SEED)
    resid_c = -_ols_fit(log_sigma, log_mstar - correction)[3]
    rho_rc, p_rc, _ = partial_rank_correlation(z, resid_c, log_sigma)
    amp = _test_fixed_correction(np.column_stack([log_sigma, z]), log_mstar, correction)
    pred_dir, _, _ = partial_rank_correlation(
        z, -_ols_fit(log_sigma, correction)[3], log_sigma)

    # Sigma-pivot sign split: below sigma_ref the response inverts (R_ML < 1),
    # so the predicted residual-z trend flips sign across the pivot.  This is
    # the sharpest shape test available in the anchor.
    sigma = legac["sigma_kms"].to_numpy(dtype=float)
    golden_flag = legac["flag_golden"].eq(1).to_numpy() if "flag_golden" in legac else np.zeros(len(legac), dtype=bool)
    pivot_split = {}
    for name, mask in (("above_sigma_ref", sigma > SIGMA_REF_DEPTH),
                       ("below_sigma_ref", sigma <= SIGMA_REF_DEPTH),
                       ("golden_above_sigma_ref", golden_flag & (sigma > SIGMA_REF_DEPTH)),
                       ("golden_below_sigma_ref", golden_flag & (sigma <= SIGMA_REF_DEPTH))):
        if mask.sum() < 30:
            continue
        ro, po, _ = partial_rank_correlation(
            z[mask], -_ols_fit(log_sigma[mask], log_mstar[mask])[3], log_sigma[mask])
        rp, pp, _ = partial_rank_correlation(
            z[mask], -_ols_fit(log_sigma[mask], correction[mask])[3], log_sigma[mask])
        pivot_split[name] = {
            "n": int(mask.sum()),
            "partial_rho_resid_z": float(ro), "p": float(po),
            "predicted_direct_rho": float(rp), "p_pred": float(pp),
        }

    quiescent = legac["flag_quiescent"].eq(1).to_numpy() if "flag_quiescent" in legac else np.zeros(len(legac), dtype=bool)
    below_pivot = sigma <= SIGMA_REF_DEPTH
    pivot_split["composition"] = {
        "below_pivot_quiescent_fraction": float(quiescent[below_pivot].mean()),
        "above_pivot_quiescent_fraction": float(quiescent[~below_pivot].mean()),
        "below_pivot_golden_fraction": float(golden_flag[below_pivot].mean()),
        "note": "Below-pivot objects are predominantly star-forming; the "
                "missing inverted branch is concentrated in the "
                "non-quiescent bulk where mass inference is least reliable.",
    }
    by_population = {}
    for name, mask in (("quiescent", quiescent), ("star_forming", ~quiescent)):
        if mask.sum() < 30:
            continue
        r_ = -_ols_fit(log_sigma[mask], log_mstar[mask])[3]
        rr, pr, _ = partial_rank_correlation(z[mask], r_, log_sigma[mask])
        rc_ = -_ols_fit(log_sigma[mask], (log_mstar - correction)[mask])[3]
        rrc, prc, _ = partial_rank_correlation(z[mask], rc_, log_sigma[mask])
        a_ = _test_fixed_correction(
            np.column_stack([log_sigma[mask], z[mask]]),
            log_mstar[mask], correction[mask])
        pd_, _, _ = partial_rank_correlation(
            z[mask], -_ols_fit(log_sigma[mask], correction[mask])[3], log_sigma[mask])
        by_population[name] = {
            "n": int(mask.sum()),
            "partial_rho_resid_z": float(rr), "p": float(pr),
            "predicted_direct_rho": float(pd_),
            "partial_rho_resid_z_corrected": float(rrc), "p_corrected": float(prc),
            "fixed_correction_amplitude": a_,
        }

    # Size-completeness sensitivity: sigma_vir exists only where an R_e
    # measurement exists (HST Sérsic fit).  Report the amplitude on the
    # size-complete subset with both dispersion proxies, and on the
    # size-missing complement, so proxy choice and sample composition are
    # separated rather than conflated.
    sigma_vir = legac["sigma_vir_kms"].to_numpy(dtype=float) if "sigma_vir_kms" in legac else np.full(len(legac), np.nan)
    vir_amp = {}
    mv = np.isfinite(sigma_vir) & (sigma_vir > 0)
    if int(mv.sum()) >= 30:
        for name, pop, sa in (
            ("all_sigma_vir", mv, sigma_vir),
            ("all_sigma_aperture", mv, sigma),
            ("quiescent_sigma_vir", mv & quiescent, sigma_vir),
            ("quiescent_sigma_aperture", mv & quiescent, sigma),
            ("star_forming_sigma_vir", mv & ~quiescent, sigma_vir),
            ("no_sigma_vir_subset", ~mv, sigma),
        ):
            if int(pop.sum()) < 30:
                continue
            psi_v = _sigma_to_psi_direct(sa[pop])
            rv = np.clip(compute_ml_response_from_depth(psi_v, z[pop]), 0.01, 100.0)
            corr_v = _sps_exponent(z[pop]) * np.log10(rv)
            vir_amp[name] = _test_fixed_correction(
                np.column_stack([np.log10(sa[pop]), z[pop]]),
                log_mstar[pop], corr_v)

    # Golden-quality subset amplitude: the BaStA golden flag marks the
    # cleanest stellar-population fits, the regime where a mass-inference
    # response should be most visible.  Reported alongside the non-golden
    # complement so the quality dependence is explicit.
    golden = golden_flag
    gold_amp = {}
    for name, pop in (("golden_all", golden), ("golden_quiescent", golden & quiescent),
                      ("non_golden", ~golden)):
        if int(pop.sum()) < 30:
            continue
        gold_amp[name] = _test_fixed_correction(
            np.column_stack([log_sigma[pop], z[pop]]),
            log_mstar[pop], correction[pop])

    # Precision-weighted amplitude: inverse-variance weighting on the
    # measured sigma errors concentrates the fit on objects with the
    # cleanest depth proxy — the natural weighting for a depth-response
    # test and a direct check of the quality-dependence morphology.
    wls_amp = {}
    if "sigma_kms_err" in legac.columns:
        _sev = legac["sigma_kms_err"].to_numpy(dtype=float)
        w_valid = np.isfinite(_sev) & (_sev > 0)
        for name, pop in (("all", w_valid), ("golden", w_valid & golden_flag),
                          ("non_golden", w_valid & ~golden_flag)):
            if int(pop.sum()) < 30:
                continue
            w = 1.0 / np.square(_sev[pop])
            D = np.column_stack([np.ones(int(pop.sum())), log_sigma[pop],
                                 z[pop], correction[pop]])
            sw = np.sqrt(w)
            f, _, rank, _ = np.linalg.lstsq(D * sw[:, None], log_mstar[pop] * sw,
                                          rcond=None)
            if rank != D.shape[1]:
                continue
            resid_w = log_mstar[pop] - D @ f
            dof = int(pop.sum()) - rank
            cov = np.linalg.pinv(D * sw[:, None])
            se_a = np.sqrt(np.sum(resid_w ** 2 * w) / dof * np.sum(cov[-1] ** 2))
            width = stats.t.ppf(0.975, dof) * se_a
            wls_amp[name] = {
                "n": int(pop.sum()),
                "median_sigma_err_kms": float(np.median(_sev[pop])),
                "amplitude": float(f[-1]),
                "amplitude_95_ci": [float(f[-1] - width), float(f[-1] + width)],
            }

    # Baseline-flexibility sensitivity: the correction's sigma-dependence is
    # nearly quadratic in log sigma, so it is collinear with the intrinsic
    # mass-dispersion curvature.  If the correction were present at unit
    # amplitude, OLS recovers it under any baseline (collinearity inflates
    # variance, not bias); a sign flip under flexible controls shows the
    # orthogonal component (the sqrt(1+z) modulation and pivot floor)
    # anticorrelates with mass.
    base_flex = {}
    for name, pop in (("all", np.ones(len(legac), dtype=bool)),
                      ("size_complete", mv), ("quiescent", quiescent),
                      ("golden", golden_flag)):
        if int(pop.sum()) < 30:
            continue
        lsq = np.column_stack([log_sigma[pop], log_sigma[pop] ** 2, z[pop]])
        entry = _test_fixed_correction(
            lsq, log_mstar[pop], correction[pop])
        # Orthogonal fraction of the correction against the flexible
        # baseline: how much identifying variance survives projection.
        _B = np.column_stack([np.ones(int(pop.sum())), lsq])
        _cp = correction[pop] - _B @ np.linalg.lstsq(_B, correction[pop], rcond=None)[0]
        entry["correction_orthogonal_variance_fraction"] = float(
            np.var(_cp) / np.var(correction[pop]))
        base_flex[name] = entry

    # Kernel-shape test: the canonical kernel fixes the z-modulation at
    # sqrt(1+z).  Fit the exponent free — correction_gamma = n_SPS * k_log *
    # (Psi - Psi_ref) * (1+z)^gamma — and compare the RSS-minimizing gamma
    # against the prespecified 0.5 (the amplitude is degenerate with the
    # predictor scale, so the profile metric is residual sum of squares; the
    # comparison F-statistic treats gamma as one additional shape parameter).
    kernel_shape = {}
    _k_log = KAPPA_GAL / (2.5 * RESPONSE_KERNEL_N_REF)
    _psi = _sigma_to_psi_direct(sigma)
    for _nm, _mk in (("all", np.ones(len(z), dtype=bool)),
                     ("golden", golden_flag),
                     ("quiescent", quiescent)):
        if int(_mk.sum()) < 30:
            continue
        _Xk = np.column_stack([np.ones(int(_mk.sum())), log_sigma[_mk], z[_mk]])
        _gammas = np.linspace(0.0, 1.5, 61)
        _rss, _amps = [], []
        for _g in _gammas:
            _cg = (_sps_exponent(z[_mk]) * _k_log
                   * (_psi[_mk] - PHI_REF_0) * (1.0 + z[_mk]) ** _g)
            _D = np.column_stack([_Xk, _cg])
            _f = np.linalg.lstsq(_D, log_mstar[_mk], rcond=None)[0]
            _rss.append(float(np.sum((log_mstar[_mk] - _D @ _f) ** 2)))
            _amps.append(float(_f[-1]))
        _rss = np.asarray(_rss)
        _i05 = int(np.argmin(np.abs(_gammas - 0.5)))
        _ib = int(np.argmin(_rss))
        _dof = int(_mk.sum()) - _Xk.shape[1] - 1
        _fstat = float(max(_rss[_i05] - _rss[_ib], 0.0) / _rss[_ib] * _dof)
        kernel_shape[_nm] = {
            "n": int(_mk.sum()),
            "gamma_grid": [float(g) for g in _gammas],
            "rss_profile": _rss.tolist(),
            "gamma_best": float(_gammas[_ib]),
            "gamma_canonical": 0.5,
            "amplitude_at_best_gamma": float(_amps[_ib]),
            "amplitude_at_canonical": float(_amps[_i05]),
            "delta_rss_canonical_minus_best": float(_rss[_i05] - _rss[_ib]),
            "f_stat_canonical_vs_best": _fstat,
            "p_canonical_vs_best": float(stats.f.sf(_fstat, 1, _dof)) if _dof > 0 else None,
            "note": "RSS profile; z-lever within LEGA-C is ~14% in sqrt(1+z).",
        }

    # Non-additive cross-term amplitude: the sigma^2 x sqrt(1+z) interaction
    # is the only correction component an additive baseline cannot absorb.
    z_interaction = _z_interaction_amplitude(
        sigma, z, log_mstar,
        (("all", np.ones(len(z), dtype=bool)),
         ("golden", golden_flag),
         ("quiescent", quiescent)),
    )

    # Depth-map sensitivity: the adopted direct map uses Psi ~ sigma^2,
    # whereas the sigma->halo calibration (M_h ~ sigma^5, Psi ~ M_h^(2/3))
    # implies Psi ~ sigma^(10/3).  Test the latter with and without the
    # standard virial redshift drift to expose normalization dependence.
    depth_map_sensitivity = {}
    _psi200 = get_potential_depth_from_log_mh(LOG_MH_AT_SIGMA_REF)
    _klog = KAPPA_GAL / (2.5 * RESPONSE_KERNEL_N_REF)
    for _nm, _psi in (
            ("direct_sigma2", _sigma_to_psi_direct(sigma)),
            ("virial_shape_no_z_drift", _psi200 * (sigma / SIGMA_REF) ** (10.0 / 3.0)),
            ("virial_shape_with_z_drift",
             _psi200 * (sigma / SIGMA_REF) ** (10.0 / 3.0) / (1.0 + z))):
        _cc = _sps_exponent(z) * _klog * (_psi - PHI_REF_0) * np.sqrt(1.0 + z)
        _pivot = SIGMA_REF_DEPTH if _nm == "direct_sigma2" else float(
            SIGMA_REF * (PHI_REF_0 / _psi200) ** (3.0 / 10.0))
        depth_map_sensitivity[_nm] = {
            "pivot_sigma_kms": float(_pivot),
            "all": _test_fixed_correction(
                np.column_stack([log_sigma, z]), log_mstar, _cc),
            "golden": _test_fixed_correction(
                np.column_stack([log_sigma[golden_flag], z[golden_flag]]),
                log_mstar[golden_flag], _cc[golden_flag]),
        }

    # Sigma-floor sensitivity: below the LEGA-C resolution floor (~60-80
    # km/s) dispersions are poorly constrained and the correction saturates
    # at its pivot floor, so the amplitude is identified mostly by the
    # below-pivot tail.  Report the amplitude across a low-sigma cut grid.
    floor_sens = {}
    for _nm, _mk0 in (("all", np.ones(len(z), dtype=bool)),
                      ("golden", golden_flag)):
        _rows = []
        for _cut in (0.0, 60.0, 80.0, 100.0, 130.0, 160.0, 200.0):
            _mk = _mk0 & (sigma > _cut)
            if int(_mk.sum()) < 30:
                continue
            _a = _test_fixed_correction(
                np.column_stack([log_sigma[_mk], z[_mk]]),
                log_mstar[_mk], correction[_mk])
            _rows.append({"sigma_min_kms": float(_cut),
                          "n": int(_mk.sum()),
                          "amplitude": _a.get("amplitude"),
                          "amplitude_95_ci": _a.get("amplitude_95_ci")})
        floor_sens[_nm] = _rows

    # Pivot-step contrast: the non-collinear identifying feature of the
    # correction is the mean offset between below-pivot (negative correction)
    # and above-pivot objects.  Compare the observed residual step against
    # the predicted correction step — the cleanest interpretable version of
    # the amplitude question, isolating the component a flexible baseline
    # cannot absorb.
    step_contrast = {}
    for _nm, _mk in (("all", np.ones(len(z), dtype=bool)),
                     ("golden", golden_flag)):
        _bel = (sigma[_mk] <= SIGMA_REF_DEPTH)
        if int(_bel.sum()) < 20 or int((~_bel).sum()) < 20:
            continue
        _X = np.column_stack([np.ones(int(_mk.sum())), log_sigma[_mk], z[_mk]])
        _res = log_mstar[_mk] - _X @ np.linalg.lstsq(_X, log_mstar[_mk], rcond=None)[0]
        _cp = correction[_mk] - _X @ np.linalg.lstsq(_X, correction[_mk], rcond=None)[0]
        _obs = float(_res[~_bel].mean() - _res[_bel].mean())
        _pred = float(correction[_mk][~_bel].mean() - correction[_mk][_bel].mean())
        _pred_resid = float(_cp[~_bel].mean() - _cp[_bel].mean())
        _rng = np.random.default_rng(RNG_SEED)
        _bs = []
        for _ in range(2000):
            _i = _rng.integers(0, int(_mk.sum()), int(_mk.sum()))
            _b = _bel[_i]
            if _b.sum() >= 20 and (~_b).sum() >= 20:
                _design_draw = _X[_i]
                _mass_draw = log_mstar[_mk][_i]
                _draw = _mass_draw - _design_draw @ np.linalg.lstsq(
                    _design_draw, _mass_draw, rcond=None
                )[0]
                _bs.append(_draw[~_b].mean() - _draw[_b].mean())
        _bs = np.asarray(_bs)
        step_contrast[_nm] = {
            "n_below": int(_bel.sum()), "n_above": int((~_bel).sum()),
            "observed_step_dex": _obs,
            "observed_step_ci95": [float(np.percentile(_bs, 2.5)),
                                   float(np.percentile(_bs, 97.5))],
            "predicted_step_dex": _pred,
            "predicted_step_residual_space_dex": _pred_resid,
            "observed_over_predicted": float(_obs / _pred_resid) if not np.isclose(_pred_resid, 0) else None,
            "note": "The smooth baseline absorbs most of the pivot kink, so "
                    "the identifiable prediction is the residual-space step.",
        }

    # Non-parametric cross-term anatomy: residualise mass against the
    # additive [1, log sigma, (log sigma)^2, z] baseline on the full anchor,
    # then measure the residual-z slope within sigma terciles.  The canonical
    # (psi - psi_ref) structure predicts the slope rising through sigma_ref;
    # a monotone decline is structural sigma-ordered evolution.
    tercile_slopes = {}
    _Xq = np.column_stack([np.ones(len(z)), log_sigma, log_sigma ** 2, z])
    _rq = log_mstar - _Xq @ np.linalg.lstsq(_Xq, log_mstar, rcond=None)[0]
    _tq = np.quantile(sigma, [1.0 / 3.0, 2.0 / 3.0])
    for _i, (_lo, _hi) in enumerate(
            ((0.0, _tq[0]), (_tq[0], _tq[1]), (_tq[1], np.inf))):
        _tm = (sigma > _lo) & (sigma <= _hi)
        _sl, _ic = np.polyfit(z[_tm], _rq[_tm], 1)
        tercile_slopes["tercile_%d" % (_i + 1)] = {
            "sigma_range_kms": [float(_lo), float(min(_hi, sigma.max()))],
            "n": int(_tm.sum()),
            "residual_z_slope_dex_per_z": float(_sl),
        }

    # Age channel: the mass correction originates in stellar-population age
    # mis-inference, so the same psi x sqrt(1+z) cross term is an independent
    # (though jointly inferred) observable of the structure.
    age_channel = {}
    if "age_mw_log_yr" in legac.columns:
        _age = legac["age_mw_log_yr"].to_numpy(dtype=float)
        _am = np.isfinite(_age) & (sigma > 0)
        if int(_am.sum()) >= 30:
            age_channel["cross_term_amplitude"] = _z_interaction_amplitude(
                sigma, z, _age, (("all", _am),))
            _aa = _test_fixed_correction(
                np.column_stack([log_sigma[_am], z[_am]]),
                _age[_am], correction[_am])
            age_channel["correction_amplitude_on_age"] = _aa
            age_channel["n"] = int(_am.sum())
            _ra = _age - _Xq @ np.linalg.lstsq(_Xq, _age, rcond=None)[0]
            _at = {}
            for _i, (_lo, _hi) in enumerate(
                    ((0.0, _tq[0]), (_tq[0], _tq[1]), (_tq[1], np.inf))):
                _tm = (sigma > _lo) & (sigma <= _hi) & _am
                if int(_tm.sum()) >= 10:
                    _at["tercile_%d" % (_i + 1)] = {
                        "n": int(_tm.sum()),
                        "residual_z_slope_dex_per_z": float(
                            np.polyfit(z[_tm], _ra[_tm], 1)[0]),
                    }
            age_channel["sigma_tercile_residual_z_slopes"] = _at

    # Nonparametric shape check: the response is convex in sigma through the
    # (Psi - Psi_ref) term, so a single amplitude coefficient can hide shape
    # mismatch.  Bin on the predicted correction and compare binned mean
    # residuals (baseline linear in log sigma and z, as in the amplitude
    # test) against binned mean predictions; report the across-bin trend of
    # observed-minus-baseline versus predicted.
    shape_bins = {}
    for _nm, _mk in (("all", np.ones(len(z), dtype=bool)),
                     ("golden", golden_flag)):
        if int(_mk.sum()) < 60:
            continue
        _Xb = np.column_stack([np.ones(int(_mk.sum())), log_sigma[_mk], z[_mk]])
        _rb = log_mstar[_mk] - _Xb @ np.linalg.lstsq(_Xb, log_mstar[_mk], rcond=None)[0]
        _cb = correction[_mk]
        _nb = min(8, int(_mk.sum()) // 40)
        _qs = np.quantile(_cb, np.linspace(0, 1, _nb + 1))
        _bins, _pm, _om, _nn = [], [], [], []
        for _i in range(_nb):
            _bm = (_cb >= _qs[_i]) & (_cb <= _qs[_i + 1] if _i == _nb - 1 else _cb < _qs[_i + 1])
            if _bm.sum() < 10:
                continue
            _bins.append([float(_qs[_i]), float(_qs[_i + 1])])
            _pm.append(float(np.mean(_cb[_bm])))
            _om.append(float(np.mean(_rb[_bm])))
            _nn.append(int(_bm.sum()))
        if len(_pm) >= 4:
            _rho_s, _p_s = stats.spearmanr(_pm, _om)
            _sl, _ic = np.polyfit(_pm, _om, 1)
            shape_bins[_nm] = {
                "n": int(_mk.sum()), "n_bins": len(_pm),
                "bins": _bins, "predicted_mean": _pm,
                "observed_mean_residual": _om, "bin_n": _nn,
                "spearman_bin_trend": float(_rho_s), "p": float(_p_s),
                "binned_slope_obs_vs_pred": float(_sl),
            }

    # Errors-in-variables check: sigma measurement noise attenuates the fitted
    # amplitude by roughly the noise-to-signal ratio of the correction itself.
    # Reliability = var(correction) / (var(correction) + var(noise)).
    if "sigma_kms_err" in legac.columns:
        se = legac["sigma_kms_err"].to_numpy(dtype=float)
        dpsi = _sigma_to_psi_direct(sigma) * 2.0 * np.nan_to_num(se / sigma, nan=0.0)
        k_log10 = KAPPA_GAL / (2.5 * RESPONSE_KERNEL_N_REF)
        dlogr = k_log10 * np.sqrt(1.0 + z) * dpsi
        eiv_noise_var = float(np.nanmean((_sps_exponent(z) * dlogr) ** 2))
        eiv_reliability = float(np.var(correction) / (np.var(correction) + eiv_noise_var))
    else:
        eiv_reliability = None

    # Selection forward model: the LEGA-C primary selection is a K_s flux
    # limit, which truncates the mass distribution increasingly with z and
    # manufactures a positive residual-z trend independent of any physics.
    # The truncation is modeled with an empirical mass limit M_lim(z) fit to
    # the lower envelope of the observed mass distribution and the standard
    # inverse-Mills correction for a lower-truncated Gaussian conditional.
    # Reported across envelope quantiles and on the mass-complete subset.
    from scipy.stats import norm as _norm
    sel_fm = {"mass_limit_model": {}, "mills_corrected": {}, "mass_complete": {}}
    _zb = np.linspace(0.56, 1.04, 9)
    _X = np.column_stack([np.ones(len(z)), log_sigma])
    _cf = np.linalg.lstsq(_X, log_mstar, rcond=None)[0]
    _resid = log_mstar - _X @ _cf
    _sres = float(np.std(_resid))
    for _q in (2.0, 5.0, 10.0):
        _cz, _ml = [], []
        for _i in range(len(_zb) - 1):
            _m = (z >= _zb[_i]) & (z < _zb[_i + 1])
            if _m.sum() > 50:
                _cz.append(0.5 * (_zb[_i] + _zb[_i + 1]))
                _ml.append(float(np.percentile(log_mstar[_m], _q)))
        if len(_cz) < 4:
            continue
        _bb, _aa = np.polyfit(_cz, _ml, 1)
        mlim = _aa + _bb * z
        key = f"q{int(_q)}"
        sel_fm["mass_limit_model"][key] = {"intercept": float(_aa), "slope": float(_bb)}
        alpha = (mlim - _X @ _cf) / _sres
        mills = _sres * _norm.pdf(alpha) / np.maximum(1 - _norm.cdf(alpha), 1e-10)
        resid_mc = _resid - mills
        _ymc = log_mstar - mills
        sel_fm["mills_corrected"][key] = {}
        _zi_mc = _z_interaction_amplitude(
            sigma, z, _ymc, (("all", np.ones(len(z), dtype=bool)),))
        sel_fm["mills_corrected"][key]["cross_term_amplitude"] = _zi_mc.get("all")
        sel_fm["mills_corrected"][key]["correction_amplitude_linear_baseline"] = (
            _test_fixed_correction(
                np.column_stack([log_sigma, z]), _ymc, correction))
        sel_fm["mills_corrected"][key]["correction_amplitude_quadratic_baseline"] = (
            _test_fixed_correction(
                np.column_stack([log_sigma, log_sigma ** 2, z]), _ymc, correction))
        for _nm, _mk in (("all", np.ones(len(z), dtype=bool)),
                         ("above_sigma_ref", sigma > SIGMA_REF_DEPTH),
                         ("below_sigma_ref", sigma <= SIGMA_REF_DEPTH),
                         ("quiescent", quiescent)):
            if _mk.sum() < 30:
                continue
            rr, pp, _ = partial_rank_correlation(z[_mk], resid_mc[_mk], log_sigma[_mk])
            sel_fm["mills_corrected"][key][_nm] = {
                "n": int(_mk.sum()),
                "partial_rho_resid_z": float(rr), "p": float(pp),
            }
        if _q == 5.0:
            _mc = log_mstar >= (_aa + _bb * float(z.max()))
            for _nm, _mk in (("all", _mc),
                             ("above_sigma_ref", _mc & (sigma > SIGMA_REF_DEPTH)),
                             ("below_sigma_ref", _mc & (sigma <= SIGMA_REF_DEPTH))):
                if _mk.sum() < 30:
                    continue
                rr, pp, _ = partial_rank_correlation(z[_mk], _resid[_mk], log_sigma[_mk])
                sel_fm["mass_complete"][_nm] = {
                    "n": int(_mk.sum()),
                    "partial_rho_resid_z": float(rr), "p": float(pp),
                }
    sel_fm["note"] = (
        "M_lim(z) fit to the q-percentile lower envelope of the observed "
        "mass distribution in z bins; the Mills term subtracts the expected "
        "residual of a Gaussian conditional truncated below at the limit. "
        "Mass-complete subset retains objects above M_lim at z_max (no "
        "z-dependent truncation)."
    )

    # Volume-comparable control: a z-independent mass cut at M_lim(z_max)
    # (+0/0.2/0.4 dex margins) removes the redshift-dependent flux floor.
    # Track the cross term and pivot trends across this grid to quantify
    # selection sensitivity, without treating subset attenuation as a unique
    # causal decomposition.
    vc_control = {}
    if "q5" in sel_fm.get("mass_limit_model", {}):
        _aa5 = sel_fm["mass_limit_model"]["q5"]["intercept"]
        _bb5 = sel_fm["mass_limit_model"]["q5"]["slope"]
        _floor = _aa5 + _bb5 * float(z.max())
        for _extra in (0.0, 0.2, 0.4):
            _vc = log_mstar >= (_floor + _extra)
            _key = "mass_floor_plus_%.1f" % _extra
            _row = {"mass_cut": float(_floor + _extra), "n": int(_vc.sum())}
            if int(_vc.sum()) >= 30:
                _zi = _z_interaction_amplitude(
                    sigma, z, log_mstar, (("all", _vc),))
                if "all" in _zi:
                    _row["cross_term_amplitude"] = _zi["all"]["amplitude"]
                    _row["cross_term_se"] = _zi["all"]["amplitude_se"]
                for _pnm, _pm in (("above_sigma_ref", sigma > SIGMA_REF_DEPTH),
                                  ("below_sigma_ref", sigma <= SIGMA_REF_DEPTH)):
                    _mm = _vc & _pm
                    if int(_mm.sum()) < 30:
                        continue
                    _rvc = log_mstar[_mm] - np.column_stack(
                        [np.ones(int(_mm.sum())), log_sigma[_mm]]) @ np.linalg.lstsq(
                        np.column_stack([np.ones(int(_mm.sum())), log_sigma[_mm]]),
                        log_mstar[_mm], rcond=None)[0]
                    _rr, _pp, _ = partial_rank_correlation(
                        z[_mm], _rvc, log_sigma[_mm])
                    _row[_pnm] = {"n": int(_mm.sum()),
                                  "partial_rho_resid_z": float(_rr), "p": float(_pp)}
                _al = _test_fixed_correction(
                    np.column_stack([log_sigma[_vc], z[_vc]]),
                    log_mstar[_vc], correction[_vc])
                _aq = _test_fixed_correction(
                    np.column_stack([log_sigma[_vc], log_sigma[_vc] ** 2, z[_vc]]),
                    log_mstar[_vc], correction[_vc])
                _row["prespecified_baseline_amplitude"] = _al
                _row["quadratic_baseline_amplitude"] = _aq
            vc_control[_key] = _row
        vc_control["note"] = (
            "z-independent mass cuts above the flux-limit floor at z_max; "
            "attenuation across this grid measures sensitivity to flux "
            "selection.  Because the cuts act on observed masses and change "
            "composition, they do not uniquely apportion selection, "
            "structural evolution, and response contributions."
        )

    # Mass-excess channel: the response predicts M* - M_dyn to track the
    # correction.  Evaluate both fixed-unity excess and free dynamical
    # baselines; the per-object spread ratio is not the ensemble power.
    mass_excess = {}
    mdyn = legac["log_Mdyn"].to_numpy(dtype=float) if "log_Mdyn" in legac else np.full(len(legac), np.nan)
    mmd = np.isfinite(mdyn)
    if int(mmd.sum()) >= 30:
        excess = log_mstar[mmd] - mdyn[mmd]
        pred_exc = (_sps_exponent(z[mmd]) * log_resp[mmd])
        r_me, p_me, n_me = partial_rank_correlation(
            pred_exc, excess, np.column_stack([log_sigma[mmd], z[mmd]]))
        def _me_sensitivity(mask):
            return {
                "fixed_unity_excess_given_z": _test_fixed_correction(
                    z[mask, None], log_mstar[mask] - mdyn[mask],
                    correction[mask]),
                "mstar_given_mdyn_z": _test_fixed_correction(
                    np.column_stack([mdyn[mask], z[mask]]),
                    log_mstar[mask], correction[mask]),
                "mstar_given_mdyn_z_quiescent": _test_fixed_correction(
                    np.column_stack([mdyn[mask], z[mask], quiescent[mask]]),
                    log_mstar[mask], correction[mask]),
                "mstar_given_mdyn_sigma_z_quiescent": _test_fixed_correction(
                    np.column_stack([mdyn[mask], log_sigma[mask], z[mask],
                                     quiescent[mask]]),
                    log_mstar[mask], correction[mask]),
                "mstar_given_mdyn2_sigma_z_quiescent": _test_fixed_correction(
                    np.column_stack([mdyn[mask], mdyn[mask] ** 2,
                                     log_sigma[mask], z[mask], quiescent[mask]]),
                    log_mstar[mask], correction[mask]),
            }

        mass_excess = {
            "n": int(n_me),
            "partial_rho": float(r_me), "p": float(p_me),
            "predicted_signal_spread_dex": float(np.std(pred_exc)),
            "observed_excess_scatter_dex": float(np.std(excess)),
            "signal_to_scatter": float(np.std(pred_exc) / np.std(excess)),
            "baseline_sensitivity": _me_sensitivity(mmd),
            "baseline_sensitivity_golden": (
                _me_sensitivity(mmd & golden_flag)
                if int((mmd & golden_flag).sum()) >= 30 else None),
            "note": (
                "The per-object signal-to-scatter ratio is not the ensemble "
                "detectability at N>2500.  The fixed-unity excess and free "
                "dynamical-baseline fits give different amplitudes; "
                "population and sigma controls further reduce the positive "
                "free-baseline result.  Baseline dependence, not noise "
                "alone, limits interpretation."
            ),
        }

    out = {
        "description": (
            "LEGA-C DR3 low-redshift anchor (separate stratum, z=0.56-1.04, "
            "primary spectra with measured stellar sigma and BaStA masses). "
            "Residual-z trends use the conventional (y - fit) sign convention, "
            "matching the T6 conventional-sign reporting. The direct-map "
            "prediction is the residual-z trend of the correction itself."
        ),
        "n": int(n_ms),
        "z_range": [float(z.min()), float(z.max())],
        "rho_sigma_mstar_given_z": float(rho_ms),
        "p_sigma_mstar": float(p_ms),
        "residual_z_trend": {
            "partial_rho": float(rho_r), "p": float(p_r),
            "ci_95": [float(ci_r[0]), float(ci_r[1])],
            "predicted_direct_rho": float(pred_dir),
        },
        "corrected_residual_z_trend": {
            "partial_rho": float(rho_rc), "p": float(p_rc),
            "z_trend_improved": bool(abs(rho_rc) < abs(rho_r)),
        },
        "sigma_pivot_split": pivot_split,
        "eiv_reliability": eiv_reliability,
        "selection_forward_model": sel_fm,
        "mass_excess_channel": mass_excess,
        "fixed_correction_amplitude": amp,
        "size_completeness_amplitude": vir_amp,
        "golden_amplitude": gold_amp,
        "precision_weighted_amplitude": wls_amp,
        "baseline_flexibility_amplitude": base_flex,
        "kernel_shape": kernel_shape,
        "z_interaction_amplitude": z_interaction,
        "depth_map_sensitivity": depth_map_sensitivity,
        "sigma_floor_sensitivity": floor_sens,
        "pivot_step_contrast": step_contrast,
        "sigma_tercile_residual_z_slopes": tercile_slopes,
        "volume_comparable_control": vc_control,
        "age_channel": age_channel,
        "binned_shape_check": shape_bins,
        "by_population": by_population,
    }

    if "age_mw_log_yr" in legac.columns:
        age = legac["age_mw_log_yr"].to_numpy(dtype=float)
        valid = np.isfinite(age)
        golden = legac["flag_golden"].eq(1).to_numpy() if "flag_golden" in legac else np.zeros(len(legac), dtype=bool)
        age_sub = {}
        for name, mask in (("all", valid), ("quiescent", valid & quiescent),
                           ("all_golden", valid & golden), ("quiescent_golden", valid & quiescent & golden)):
            if mask.sum() < 30:
                continue
            controls_mass = np.column_stack([log_mstar[mask], z[mask]])
            controls_resp = np.column_stack([log_resp[mask], z[mask]])
            r1, p1, n1 = partial_rank_correlation(log_resp[mask], age[mask], controls_mass)
            r2, p2, _ = partial_rank_correlation(log_mstar[mask], age[mask], controls_resp)
            age_sub[name] = {
                "n": int(n1),
                "rho_age_response_given_mstar_z": float(r1), "p": float(p1),
                "rho_age_mstar_given_response_z": float(r2), "p_reverse": float(p2),
            }
        out["age_decoupling"] = age_sub

    pooled = pd.concat(
        [legac[["z", "sigma_kms", "log_Mstar_obs"]],
         highz[["z", "sigma_kms", "log_Mstar_obs"]]],
        ignore_index=True)
    ls = np.log10(pooled["sigma_kms"].to_numpy(dtype=float))
    lm = pooled["log_Mstar_obs"].to_numpy(dtype=float)
    zp = pooled["z"].to_numpy(dtype=float)
    resid_p = -_ols_fit(ls, lm)[3]
    rho_p, p_p, n_p = partial_rank_correlation(zp, resid_p, ls)
    out["cross_regime_pooled"] = {
        "n": int(n_p),
        "partial_rho_resid_z_given_sigma": float(rho_p), "p": float(p_p),
        "note": (
            "Pooled LEGA-C+high-z residual-z partial; cross-catalog mass-system "
            "offsets are a caveat, the within-stratum trends are primary."
        ),
    }
    return out


# ---------------------------------------------------------------------------
# Test T8: Mid-redshift emission anchor (KMOS3D)
# ---------------------------------------------------------------------------

def _test_midz_anchor(kmos):
    """
    T8 — Mid-redshift emission anchor on KMOS3D (z ~ 0.6-2.7, separate
    stratum).  The integrated H-alpha line width (intrinsic dispersion plus
    beam-smeared rotation) is used as an emission-tracer dynamical-depth
    proxy, with the same sigma->Psi map.  The stratum extends the kernel's
    redshift lever to sqrt(1+z) = 1.26-1.92 and sits largely below the
    sigma_ref pivot, where the predicted response inverts — the cleanest
    regime for a directional test.  quality_flag=0 marks the clean line-fit
    subset.
    """
    log_sigma = np.log10(kmos["sigma_kms"].to_numpy(dtype=float))
    log_mstar = kmos["log_Mstar_obs"].to_numpy(dtype=float)
    z = kmos["z"].to_numpy(dtype=float)
    sigma = kmos["sigma_kms"].to_numpy(dtype=float)
    correction = _sps_exponent(z) * np.log10(
        kmos["ml_response_direct_depth"].to_numpy(dtype=float))
    clean = (kmos["quality_flag"].eq(0).to_numpy()
             if "quality_flag" in kmos else np.ones(len(kmos), dtype=bool))

    rho_ms, p_ms, n_ms = partial_rank_correlation(log_sigma, log_mstar, z)

    def _trends(mask):
        r_ = -_ols_fit(log_sigma[mask], log_mstar[mask])[3]
        ro, po, _ = partial_rank_correlation(z[mask], r_, log_sigma[mask])
        rp, pp, _ = partial_rank_correlation(
            z[mask], -_ols_fit(log_sigma[mask], correction[mask])[3], log_sigma[mask])
        return {
            "n": int(mask.sum()),
            "partial_rho_resid_z": float(ro), "p": float(po),
            "predicted_direct_rho": float(rp), "p_pred": float(pp),
        }

    out = {
        "description": (
            "KMOS3D mid-redshift emission anchor (z=0.60-2.68, integrated "
            "H-alpha widths). Residual-z trends use the conventional "
            "(y - fit) convention. The integrated line width carries beam-"
            "smeared rotation support, so the emission-tracer caveat applies."),
        "n": int(n_ms),
        "z_range": [float(z.min()), float(z.max())],
        "rho_sigma_mstar_given_z": float(rho_ms), "p_sigma_mstar": float(p_ms),
        "residual_z_trend": _trends(np.ones(len(kmos), dtype=bool)),
        "clean_subset_trend": _trends(clean) if clean.sum() >= 30 else None,
        "sigma_pivot_split": {
            name: _trends(m) for name, m in (
                ("above_sigma_ref", sigma > SIGMA_REF_DEPTH),
                ("below_sigma_ref", sigma <= SIGMA_REF_DEPTH),
                ("clean_above_sigma_ref", clean & (sigma > SIGMA_REF_DEPTH)),
                ("clean_below_sigma_ref", clean & (sigma <= SIGMA_REF_DEPTH)))
            if m.sum() >= 30},
        "fixed_correction_amplitude": _test_fixed_correction(
            np.column_stack([log_sigma, z]), log_mstar, correction),
        "clean_amplitude": (_test_fixed_correction(
            np.column_stack([log_sigma[clean], z[clean]]),
            log_mstar[clean], correction[clean]) if clean.sum() >= 30 else None),
    }

    # Kernel-shape RSS profile — the mid-z range supplies a ~50% lever in
    # sqrt(1+z), substantially wider than the low-z anchor's 14%.
    _k_log = KAPPA_GAL / (2.5 * RESPONSE_KERNEL_N_REF)
    _psi = _sigma_to_psi_direct(sigma)
    kernel_shape = {}
    for _nm, _mk in (("all", np.ones(len(z), dtype=bool)), ("clean", clean)):
        if int(_mk.sum()) < 30:
            continue
        _Xk = np.column_stack([np.ones(int(_mk.sum())), log_sigma[_mk], z[_mk]])
        _gammas = np.linspace(0.0, 1.5, 61)
        _rss, _amps = [], []
        for _g in _gammas:
            _cg = (_sps_exponent(z[_mk]) * _k_log
                   * (_psi[_mk] - PHI_REF_0) * (1.0 + z[_mk]) ** _g)
            _D = np.column_stack([_Xk, _cg])
            _f = np.linalg.lstsq(_D, log_mstar[_mk], rcond=None)[0]
            _rss.append(float(np.sum((log_mstar[_mk] - _D @ _f) ** 2)))
            _amps.append(float(_f[-1]))
        _rss = np.asarray(_rss)
        _i05 = int(np.argmin(np.abs(_gammas - 0.5)))
        _ib = int(np.argmin(_rss))
        _dof = int(_mk.sum()) - _Xk.shape[1] - 1
        _fstat = float(max(_rss[_i05] - _rss[_ib], 0.0) / _rss[_ib] * _dof)
        kernel_shape[_nm] = {
            "n": int(_mk.sum()),
            "gamma_best": float(_gammas[_ib]),
            "gamma_canonical": 0.5,
            "amplitude_at_best_gamma": float(_amps[_ib]),
            "amplitude_at_canonical": float(_amps[_i05]),
            "delta_rss_canonical_minus_best": float(_rss[_i05] - _rss[_ib]),
            "f_stat_canonical_vs_best": _fstat,
            "p_canonical_vs_best": float(stats.f.sf(_fstat, 1, _dof)) if _dof > 0 else None,
            "note": "RSS profile; z-lever ~50% in sqrt(1+z) across z=0.6-2.7.",
        }
    out["kernel_shape"] = kernel_shape

    # Non-additive cross-term amplitude (see T7): the sigma^2 x sqrt(1+z)
    # interaction is the only component an additive baseline cannot absorb.
    # Integrated widths carry a z-dependent beam-smearing component, so a
    # nonzero amplitude here can reflect instrumental cross-talk as well as
    # a physical mass-depth-redshift coupling.
    out["z_interaction_amplitude"] = _z_interaction_amplitude(
        sigma, z, log_mstar,
        (("all", np.ones(len(z), dtype=bool)),
         ("clean", clean),
         ("clean_sigma_gt50", clean & (sigma > 50.0))),
    )

    # Sigma-floor sensitivity: integrated widths near the KMOS resolution
    # floor (~30-60 km/s) carry near-identical floor corrections and are
    # unresolved-dispersion systems, so the fitted amplitude can be carried
    # by that tail.  Report the amplitude across a low-sigma cut grid for
    # the full stratum and the clean subset.
    floor_sens = {}
    for _nm, _mk0 in (("all", np.ones(len(z), dtype=bool)), ("clean", clean)):
        _rows = []
        for _cut in (0.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0):
            _mk = _mk0 & (sigma > _cut)
            if int(_mk.sum()) < 30:
                continue
            _a = _test_fixed_correction(
                np.column_stack([log_sigma[_mk], z[_mk]]),
                log_mstar[_mk], correction[_mk])
            _rows.append({"sigma_min_kms": float(_cut),
                          "n": int(_mk.sum()),
                          "amplitude": _a.get("amplitude"),
                          "amplitude_95_ci": _a.get("amplitude_95_ci")})
        floor_sens[_nm] = _rows
    out["sigma_floor_sensitivity"] = floor_sens

    # Volume-comparable control (see T7): z-independent mass cuts above the
    # flux-limit floor at z_max measure how much of the pivot-trend and
    # cross-term structure is selection-manufactured.  KMOS3D is emission-
    # flux selected, so the mass floor is an approximate control.
    vc_control = {}
    _zb = np.linspace(z.min(), z.max() + 0.01, 9)
    _cz, _ml = [], []
    for _i in range(len(_zb) - 1):
        _m = (z >= _zb[_i]) & (z < _zb[_i + 1])
        if _m.sum() > 30:
            _cz.append(0.5 * (_zb[_i] + _zb[_i + 1]))
            _ml.append(float(np.percentile(log_mstar[_m], 5.0)))
    if len(_cz) >= 4:
        _bb, _aa = np.polyfit(_cz, _ml, 1)
        _floor = _aa + _bb * float(z.max())
        for _extra in (0.0, 0.2):
            _vc = (log_mstar >= (_floor + _extra)) & (sigma > 50.0)
            _key = "mass_floor_plus_%.1f" % _extra
            _row = {"mass_cut": float(_floor + _extra), "n": int(_vc.sum()),
                    "note": "sigma>50 km/s resolved-width subset only."}
            for _pnm, _pm in (("above_sigma_ref", sigma > SIGMA_REF_DEPTH),
                              ("below_sigma_ref", sigma <= SIGMA_REF_DEPTH)):
                _mm = _vc & _pm
                if int(_mm.sum()) < 30:
                    continue
                _X1 = np.column_stack([np.ones(int(_mm.sum())), log_sigma[_mm]])
                _rvc = log_mstar[_mm] - _X1 @ np.linalg.lstsq(
                    _X1, log_mstar[_mm], rcond=None)[0]
                _rr, _pp, _ = partial_rank_correlation(z[_mm], _rvc, log_sigma[_mm])
                _row[_pnm] = {"n": int(_mm.sum()),
                              "partial_rho_resid_z": float(_rr), "p": float(_pp)}
            # Prespecified-baseline amplitude on the volume-comparable subset
            if int(_vc.sum()) >= 30:
                _al = _test_fixed_correction(
                    np.column_stack([log_sigma[_vc], z[_vc]]),
                    log_mstar[_vc], correction[_vc])
                _aq = _test_fixed_correction(
                    np.column_stack([log_sigma[_vc], log_sigma[_vc] ** 2, z[_vc]]),
                    log_mstar[_vc], correction[_vc])
                _row["prespecified_baseline_amplitude"] = _al
                _row["quadratic_baseline_amplitude"] = _aq
            vc_control[_key] = _row
        vc_control["mass_limit_model"] = {"intercept": float(_aa), "slope": float(_bb)}
    out["volume_comparable_control"] = vc_control

    # Pivot-step contrast on resolved-sigma objects: the identifying
    # non-collinear feature is the mean offset across the sigma_ref pivot.
    step_contrast = {}
    for _nm, _mk in (("all", np.ones(len(z), dtype=bool)),
                     ("clean", clean),
                     ("clean_sigma_gt50", clean & (sigma > 50.0))):
        _bel = (sigma[_mk] <= SIGMA_REF_DEPTH)
        if int(_bel.sum()) < 20 or int((~_bel).sum()) < 20:
            continue
        _X = np.column_stack([np.ones(int(_mk.sum())), log_sigma[_mk], z[_mk]])
        _res = log_mstar[_mk] - _X @ np.linalg.lstsq(_X, log_mstar[_mk], rcond=None)[0]
        _cp = correction[_mk] - _X @ np.linalg.lstsq(_X, correction[_mk], rcond=None)[0]
        _obs = float(_res[~_bel].mean() - _res[_bel].mean())
        _pred = float(correction[_mk][~_bel].mean() - correction[_mk][_bel].mean())
        _pred_resid = float(_cp[~_bel].mean() - _cp[_bel].mean())
        _rng = np.random.default_rng(RNG_SEED)
        _bs = []
        for _ in range(2000):
            _i = _rng.integers(0, int(_mk.sum()), int(_mk.sum()))
            _b = _bel[_i]
            if _b.sum() >= 20 and (~_b).sum() >= 20:
                _design_draw = _X[_i]
                _mass_draw = log_mstar[_mk][_i]
                _draw = _mass_draw - _design_draw @ np.linalg.lstsq(
                    _design_draw, _mass_draw, rcond=None
                )[0]
                _bs.append(_draw[~_b].mean() - _draw[_b].mean())
        _bs = np.asarray(_bs)
        step_contrast[_nm] = {
            "n_below": int(_bel.sum()), "n_above": int((~_bel).sum()),
            "observed_step_dex": _obs,
            "observed_step_ci95": [float(np.percentile(_bs, 2.5)),
                                   float(np.percentile(_bs, 97.5))],
            "predicted_step_dex": _pred,
            "predicted_step_residual_space_dex": _pred_resid,
            "observed_over_predicted": float(_obs / _pred_resid) if not np.isclose(_pred_resid, 0) else None,
            "note": "The smooth baseline absorbs most of the pivot kink, so "
                    "the identifiable prediction is the residual-space step.",
        }
    out["pivot_step_contrast"] = step_contrast
    return out


# ---------------------------------------------------------------------------
# Assessment classification
# ---------------------------------------------------------------------------

def _classify_sigma_test(t3):
    """Assess the canonical direct map using its amplitude and prediction error."""
    comparison = t3["by_tracer"]["pooled"]["fixed_correction_test"]
    interval = comparison.get("amplitude_95_ci")
    if interval is None:
        return "inconclusive_sigma_test", False
    rmse = comparison["leave_one_object_out_rmse_dex"]
    if interval[0] > 0 and interval[0] <= 1 <= interval[1] and rmse["fixed_tep"] < rmse["baseline"]:
        return "benchmark_consistent_sigma_support", True
    if interval[1] < 0 or not interval[0] <= 1 <= interval[1]:
        return "sigma_amplitude_in_tension_with_benchmark", False
    return "sigma_amplitude_compatible_but_inconclusive", False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run():
    print_status(f"STEP {STEP_NUM}: Sigma-Based Kinematic Expansion (Mass-Circularity-Breaking Test)", "INFO")

    combined, metadata = _build_combined_sample()
    if combined is None or metadata["n_measured_sigma"] < 10:
        result = {
            "step": STEP_NUM, "name": STEP_NAME, "status": "FAILED",
            "reason": "Insufficient combined kinematic data.",
        }
        with open(OUTPUT_PATH / f"step_{STEP_NUM}_{STEP_NAME}.json", "w") as f:
            json.dump(result, f, indent=2)
        return result

    print_status(f"  Combined kinematic sample: N={len(combined)}, z={metadata['z_min']:.2f}-{metadata['z_max']:.2f}", "INFO")
    print_status(f"  Sources: {metadata['source_paper_breakdown']}", "INFO")

    catalog = combined
    combined = catalog.loc[catalog["sigma_kms"] > 0].copy().reset_index(drop=True)
    print_status(f"  Fitting {len(combined)} measured dispersions", "INFO")

    # Compute sigma-only R_ML (SED-independent, R_e-independent) under both
    # sigma->depth constructions
    combined["ml_response_sigma_only"] = _compute_ml_response_sigma_only(combined)
    combined["gamma_t_sigma_only"] = combined["ml_response_sigma_only"]
    combined["ml_response_direct_depth"] = _compute_ml_response_direct_depth(combined)
    combined["ml_response_two_branch_screened"] = _compute_ml_response_two_branch_screened(combined)

    # Run all tests
    t1 = _test_mstar_sigma_evolution(combined)
    t2 = _test_fundamental_plane(combined)
    t3 = _test_gamma_sigma_only_prediction(combined)
    t4 = _test_cross_survey(combined)
    t5 = _test_highz_subset(combined, z_min=4.0)
    t6 = _test_construction_sensitivity(combined)

    legac = _load_legac()
    t7 = None
    if legac is not None and len(legac) >= 50:
        legac["ml_response_direct_depth"] = _compute_ml_response_direct_depth(legac)
        legac["ml_response_two_branch_screened"] = _compute_ml_response_two_branch_screened(legac)
        t7 = _test_lowz_anchor(legac, combined)
        # Diagnostic two-branch R_e-screened evaluation on LEGA-C (virial R_e only;
        # independent photometric Sersic R_e is not archived in the local catalog).
        _z_l = legac["z"].to_numpy(dtype=float)
        _ls_l = np.log10(legac["sigma_kms"].to_numpy(dtype=float))
        _lm_l = legac["log_Mstar_obs"].to_numpy(dtype=float)
        _gold_l = legac["flag_golden"].eq(1).to_numpy() if "flag_golden" in legac else np.zeros(len(legac), dtype=bool)
        _re_ok = legac["re_kpc"].notna().to_numpy() if "re_kpc" in legac else np.ones(len(legac), dtype=bool)
        _corr_tb_l = _sps_exponent(_z_l) * np.log10(legac["ml_response_two_branch_screened"].to_numpy(dtype=float))
        _gold_re = _gold_l & _re_ok

        def _with_overshoot(res_dict):
            if not isinstance(res_dict, dict) or res_dict.get("amplitude") is None:
                return res_dict
            ci = res_dict.get("amplitude_95_ci")
            if ci and len(ci) == 2 and ci[1] > ci[0]:
                # Exact t-based half-width is close to 1.96*se for N>=286
                se_approx = (ci[1] - ci[0]) / (2.0 * 1.96)
                res_dict["overshoot_vs_canonical_1_sigma"] = float((res_dict["amplitude"] - 1.0) / se_approx)
            return res_dict

        t7["two_branch_screened_closure"] = {
            "status": "diagnostic_only_mdyn_leakage_via_virial_re",
            "mdyn_leakage_contaminated": True,
            "photometric_re_archived_locally": False,
            "n_with_virial_re": int(_re_ok.sum()),
            "n_golden_with_virial_re": int(_gold_re.sum()),
            "imputation_policy": "strict_re_complete_only_no_1p5kpc_fallback",
            "leakage_mechanism": (
                "Independent HST/ACS F814W photometric Sersic R_e is not archived in "
                "data/interim/legac_dr3_lowz_anchor_sample.json; re_kpc is inverted from "
                "virial mass via R_e = G M_dyn / (5 sigma_vir^2). Because y_tb(q) is "
                "strictly decreasing in q = sigma^2 / (R_e g_t), Psi_TEP(R_e) is strictly "
                "increasing in M_dyn at fixed sigma, placing a monotonic function of M_dyn "
                "on the RHS of the log M_* regression. The resulting +1.60 to +2.21 "
                "amplitudes reflect circular M_dyn variance reduction and overshoot the "
                "canonical 1.0 benchmark by 6.1-10.0 sigma rather than strengthening "
                "benchmark recovery."
            ),
            "linear_baseline_all": _with_overshoot(_test_fixed_correction(
                np.column_stack([_ls_l[_re_ok], _z_l[_re_ok]]), _lm_l[_re_ok], _corr_tb_l[_re_ok]
            )) if int(_re_ok.sum()) >= 30 else None,
            "linear_baseline_golden": _with_overshoot(_test_fixed_correction(
                np.column_stack([_ls_l[_gold_re], _z_l[_gold_re]]), _lm_l[_gold_re], _corr_tb_l[_gold_re]
            )) if int(_gold_re.sum()) >= 30 else None,
            "quadratic_baseline_golden": _with_overshoot(_test_fixed_correction(
                np.column_stack([_ls_l[_gold_re], _ls_l[_gold_re] ** 2, _z_l[_gold_re]]), _lm_l[_gold_re], _corr_tb_l[_gold_re]
            )) if int(_gold_re.sum()) >= 30 else None,
            "quadratic_baseline_re_complete": _with_overshoot(_test_fixed_correction(
                np.column_stack([_ls_l[_re_ok], _ls_l[_re_ok] ** 2, _z_l[_re_ok]]), _lm_l[_re_ok], _corr_tb_l[_re_ok]
            )) if int(_re_ok.sum()) >= 30 else None,
        }

    kmos = _load_kmos3d()
    t8 = None
    if kmos is not None and len(kmos) >= 50:
        kmos["ml_response_direct_depth"] = _compute_ml_response_direct_depth(kmos)
        t8 = _test_midz_anchor(kmos)
        t8["two_branch_screened_closure"] = {
            "status": "not_applicable_no_measured_re_kpc",
            "n_with_measured_re": 0,
            "n_total": int(len(kmos)),
            "note": "Archived KMOS3D table lacks structural effective radii re_kpc; two-branch R_e screening is withheld rather than imputing a constant 1.5 kpc fallback.",
        }

    # Stratify by sigma_type (absorption vs emission) to diagnose
    # whether the primary test result is driven by mixing stellar
    # absorption-line sigma (quiescent galaxies) with gas emission-
    # line sigma (star-forming galaxies).
    absorption = combined[combined["sigma_type"] == "absorption"].reset_index(drop=True)
    emission = combined[combined["sigma_type"] == "emission"].reset_index(drop=True)
    t1_abs = _test_mstar_sigma_evolution(absorption) if len(absorption) >= 10 else {"n": len(absorption), "status": "insufficient_n"}
    t1_emi = _test_mstar_sigma_evolution(emission) if len(emission) >= 10 else {"n": len(emission), "status": "insufficient_n"}

    assessment, supportive = _classify_sigma_test(t3)

    # Print key results
    print_status("  T1 — M*-sigma zero-point evolution:", "INFO")
    obs_rho = t1["observed_residual_z_trend"]["partial_rho_resid_z_given_sigma"]
    obs_p = t1["observed_residual_z_trend"]["p"]
    corr_rho = t1["corrected_residual_z_trend"]["partial_rho_resid_z_given_sigma"]
    corr_p = t1["corrected_residual_z_trend"]["p"]
    print_status(f"    Observed  rho(resid, z | sigma) = {obs_rho:.4f} (p={obs_p:.4e})", "INFO")
    print_status(f"    Corrected rho(resid, z | sigma) = {corr_rho:.4f} (p={corr_p:.4e})", "INFO")
    print_status(f"    z-trend improved: {t1['z_trend_improved']}, scatter improved: {t1['scatter_improved']}", "INFO")

    # Stratified by sigma_type
    print_status(f"  T1a — Absorption-only (N={len(absorption)}):", "INFO")
    if isinstance(t1_abs, dict) and "observed_residual_z_trend" in t1_abs:
        abs_rho = t1_abs["observed_residual_z_trend"]["partial_rho_resid_z_given_sigma"]
        abs_p = t1_abs["observed_residual_z_trend"]["p"]
        print_status(f"    rho(resid, z | sigma) = {abs_rho:.4f} (p={abs_p:.4e})", "INFO")
    else:
        print_status(f"    Insufficient N for stratified test", "INFO")
    print_status(f"  T1b — Emission-only (N={len(emission)}):", "INFO")
    if isinstance(t1_emi, dict) and "observed_residual_z_trend" in t1_emi:
        emi_rho = t1_emi["observed_residual_z_trend"]["partial_rho_resid_z_given_sigma"]
        emi_p = t1_emi["observed_residual_z_trend"]["p"]
        print_status(f"    rho(resid, z | sigma) = {emi_rho:.4f} (p={emi_p:.4e})", "INFO")
    else:
        print_status(f"    Insufficient N for stratified test", "INFO")

    if isinstance(t2, dict) and "observed_fp" in t2:
        print_status(f"  T2 — Fundamental plane (N={t2['n']}):", "INFO")
        print_status(f"    R2 observed={t2['observed_fp']['r2']:.4f}, corrected={t2['corrected_fp']['r2']:.4f}", "INFO")
        print_status(f"    Scatter: {t2['observed_fp']['std_residual_dex']:.3f} → {t2['corrected_fp']['std_residual_dex']:.3f} dex", "INFO")

    print_status("  T3 — R_ML adds predictive power:", "INFO")
    print_status(f"    partial rho(R_ML, M* | sigma, z) = {t3['partial_rho_gamma_mstar_given_sigma_z']:.4f} "
                 f"(p={t3['p_partial_gamma_mstar_given_sigma_z']:.4e})", "INFO")

    print_status(f"  T4 — Cross-survey: {t4['n_surveys_positive_resid_z']}/{t4['n_surveys_tested']} positive resid-z", "INFO")

    if t5.get("partial_rho_resid_z_given_sigma") is not None:
        print_status(f"  T5 — High-z (z>={t5['z_min']}, N={t5['n']}):", "INFO")
        print_status(f"    rho(resid, z | sigma) = {t5['partial_rho_resid_z_given_sigma']:.4f} "
                     f"(p={t5['p_resid_z']:.4e})", "INFO")
        print_status(f"    rho(R_ML, M* | sigma, z) = {t5['partial_rho_gamma_mstar_given_sigma_z']:.4f} "
                     f"(p={t5['p_gamma_mstar']:.4e})", "INFO")

    print_status("  T6 — Construction sensitivity (conventional resid sign):", "INFO")
    for name, sub in t6["subsamples"].items():
        if "observed_resid_z_rho_conventional" not in sub:
            continue
        print_status(
            f"    {name:<30} N={sub['n']:>2} obs={sub['observed_resid_z_rho_conventional']:+.3f} "
            f"(p={sub['observed_resid_z_p']:.3f}) "
            f"pred_vir={sub['predicted_resid_z_rho_virial_map']:+.3f} "
            f"pred_dir={sub['predicted_resid_z_rho_direct_map']:+.3f} "
            f"agree_vir={sub['sign_agrees_virial_map']} agree_dir={sub['sign_agrees_direct_map']}",
            "INFO")
    sv = t6["per_survey_sign_agreement"]
    print_status(
        f"    Per-survey sign agreement: virial {sv['virial_map']['n_agree']}/{sv['virial_map']['n_tested']}, "
        f"direct {sv['direct_map']['n_agree']}/{sv['direct_map']['n_tested']}",
        "INFO")

    if isinstance(t7, dict):
        rz = t7["residual_z_trend"]
        print_status(f"  T7 — LEGA-C low-z anchor (N={t7['n']}, z={t7['z_range'][0]:.2f}-{t7['z_range'][1]:.2f}):", "INFO")
        print_status(f"    rho(resid, z | sigma) = {rz['partial_rho']:+.4f} (p={rz['p']:.3e}), predicted {rz['predicted_direct_rho']:+.3f}", "INFO")
        amp = t7.get("fixed_correction_amplitude", {})
        if isinstance(amp, dict) and amp.get("amplitude") is not None:
            print_status(f"    fixed-correction amplitude = {amp['amplitude']:.3f} CI {amp.get('amplitude_95_ci')}", "INFO")
        age = t7.get("age_decoupling", {})
        for name, sub in age.items():
            print_status(f"    age decoupling [{name}] N={sub['n']}: rho(age, R | M*, z)={sub['rho_age_response_given_mstar_z']:+.3f} (p={sub['p']:.3e}) vs reverse {sub['rho_age_mstar_given_response_z']:+.3f} (p={sub['p_reverse']:.3e})", "INFO")
        piv = t7.get("sigma_pivot_split", {})
        for name, sub in piv.items():
            if isinstance(sub, dict) and sub.get("n") is not None:
                print_status(f"    pivot split [{name}] N={sub['n']}: resid-z {sub['partial_rho_resid_z']:+.3f} vs predicted {sub['predicted_direct_rho']:+.3f}", "INFO")
        vira = t7.get("size_completeness_amplitude", {})
        for name, sub in vira.items():
            if isinstance(sub, dict) and sub.get("amplitude") is not None:
                print_status(f"    size-completeness amplitude [{name}] = {sub['amplitude']:.3f} CI {sub.get('amplitude_95_ci')}", "INFO")
        gamp = t7.get("golden_amplitude", {})
        for name, sub in gamp.items():
            if isinstance(sub, dict) and sub.get("amplitude") is not None:
                print_status(f"    golden amplitude [{name}] = {sub['amplitude']:.3f} CI {sub.get('amplitude_95_ci')}", "INFO")
        bfx = t7.get("baseline_flexibility_amplitude", {})
        for name, sub in bfx.items():
            if isinstance(sub, dict) and sub.get("amplitude") is not None:
                print_status(f"    baseline-flexible amplitude [{name}] = {sub['amplitude']:.3f} CI {sub.get('amplitude_95_ci')}", "INFO")
        for name, sub in t7.get("z_interaction_amplitude", {}).items():
            if isinstance(sub, dict) and sub.get("amplitude") is not None:
                print_status(f"    z-interaction amplitude [{name}] = {sub['amplitude']:+.3f} ± {sub.get('amplitude_se'):.3f} (canonical 1)", "INFO")

    if t8 is not None:
        print_status(f"  T8 — KMOS3D mid-z emission anchor (N={t8['n']}, z={t8['z_range'][0]:.2f}-{t8['z_range'][1]:.2f}):", "INFO")
        rz8 = t8.get("residual_z_trend", {})
        if rz8:
            print_status(f"    rho(resid, z | sigma) = {rz8['partial_rho_resid_z']:+.4f} (p={rz8['p']:.3e}), predicted {rz8['predicted_direct_rho']:+.3f}", "INFO")
        amp8 = t8.get("fixed_correction_amplitude", {})
        if isinstance(amp8, dict) and amp8.get("amplitude") is not None:
            print_status(f"    fixed-correction amplitude = {amp8['amplitude']:.3f} CI {amp8.get('amplitude_95_ci')}", "INFO")
        camp8 = t8.get("clean_amplitude", {})
        if isinstance(camp8, dict) and camp8.get("amplitude") is not None:
            print_status(f"    clean-subset amplitude = {camp8['amplitude']:.3f} CI {camp8.get('amplitude_95_ci')}", "INFO")
        for name, sub in t8.get("sigma_pivot_split", {}).items():
            print_status(f"    pivot split [{name}] N={sub['n']}: resid-z {sub['partial_rho_resid_z']:+.3f} vs predicted {sub['predicted_direct_rho']:+.3f}", "INFO")
        for name, sub in t8.get("kernel_shape", {}).items():
            print_status(f"    kernel shape [{name}]: gamma_best={sub['gamma_best']:.2f} vs canonical 0.5 (F p={sub['p_canonical_vs_best']:.3g})", "INFO")
        for name, sub in t8.get("z_interaction_amplitude", {}).items():
            if isinstance(sub, dict) and sub.get("amplitude") is not None:
                print_status(f"    z-interaction amplitude [{name}] = {sub['amplitude']:+.3f} ± {sub.get('amplitude_se'):.3f} (canonical 1)", "INFO")

    print_status(f"  Assessment: {assessment} (supportive={supportive})", "INFO")

    # Save combined sample CSV
    combined_csv = INTERIM_PATH / f"step_{STEP_NUM}_combined_kinematic_sample.csv"
    response_cols = ["object_id", "ml_response_sigma_only", "gamma_t_sigma_only", "ml_response_direct_depth"]
    catalog.merge(combined[response_cols], on="object_id", validate="one_to_one", how="left").to_csv(
        combined_csv, index=False
    )

    result = {
        "step": STEP_NUM,
        "name": STEP_NAME,
        "status": "SUCCESS",
        "assessment": assessment,
        "supportive": supportive,
        "sample": metadata,
        "tests": {
            "T1_mstar_sigma_evolution": t1,
            "T1a_absorption_only": t1_abs,
            "T1b_emission_only": t1_emi,
            "T2_fundamental_plane": t2,
            "T3_gamma_sigma_only_prediction": t3,
            "T4_cross_survey": t4,
            "T5_highz_z_ge_4": t5,
            "T6_construction_sensitivity": t6,
            "T7_lowz_anchor": t7,
            "T8_midz_emission_anchor": t8,
        },
        "methodology": {
            "description": (
                "Sigma-based mass-circularity-breaking test suite. R_ML is computed "
                "from velocity dispersion and redshift, with zero dependence on SED-fitted "
                "M* or size-based Mdyn. Two sigma->depth constructions are carried "
                "in parallel: (a) a literature-calibrated virial sigma->M_halo map "
                "whose -1.5*log10(1+z) drift encodes expanding-cosmology halo "
                "evolution, and (b) a cosmology-free direct sigma->Psi map "
                "(Psi ~ sigma^2, anchored to map (a) at z=0, sigma=200 km/s). "
                "The primary test (T1) compares the observed M*-sigma residual-z "
                "trend with the TEP-predicted direction, which is itself "
                "construction-dependent (T6). The secondary test (T3) asks whether "
                "the sigma-only R_ML adds predictive power for M*_obs beyond sigma "
                "and z individually; since R_ML is a deterministic function of "
                "(sigma, z) this partial is intrinsically low-power. Tracer "
                "stratification: absorption-line sigma (stellar dynamics, quiescent "
                "galaxies) is the primary clean tracer; emission-line sigma (gas "
                "kinematics, star-forming galaxies) is contaminated by outflows, "
                "turbulence, and beam smearing and is treated as a secondary "
                "gas-kinematics test. Residuals in T1/T2/T4/T5 are stored as "
                "(fit - y), the negative of the conventional residual; T6 reports "
                "conventional signs explicitly."
            ),
            "gamma_t_derivation": (
                f"virial map: log(M_h) = {SIGMA_SLOPE} * log10(sigma / {SIGMA_REF} km/s) "
                f"+ {LOG_MH_AT_SIGMA_REF} - 1.5*log10(1+z); "
                f"direct map: Psi = Psi_ref * (sigma/{SIGMA_REF_DEPTH:.1f} km/s)^2; "
                "R_ML uses the shared response kernel for each input depth, "
                "clipped to the canonical [0.01, 100] domain"
            ),
            "mass_correction_model": "n_SPS = 0.7 at z<=4, 0.9 at 4<z<=6, 0.5 at z>6",
            "selection": "Only measured dispersions enter T1–T6. The combined CSV retains bounds separately. T7 runs the LEGA-C DR3 low-redshift anchor and T8 the KMOS3D mid-redshift emission anchor as separate strata.",
            "kappa_gal": KAPPA_GAL,
            "combined_sample_sources": list(metadata["source_counts"].keys()),
            "mass_proxy_independence": (
                "R_ML_sigma_only is derived entirely from the velocity dispersion "
                "sigma (km/s) via a depth proxy and redshift. It has zero dependence on "
                "SED-fitted M*, half-light radius R_e, or dynamical mass M_dyn. This "
                "reduces the mass-proxy circularity but does not remove sensitivity to "
                "the adopted sigma–M_halo mapping or sample composition."
            ),
            "tracer_stratification": {
                "absorption_sources": ["Slob et al. 2025", "Esdaile et al. 2021", "Tanaka et al. 2019", "Carnall et al. 2023", "Ito et al. 2026"],
                "absorption_description": "Stellar absorption-line sigma (quiescent galaxies, clean dynamical tracer)",
                "emission_description": "Gas emission-line sigma (star-forming galaxies, contaminated by outflows/turbulence)",
                "primary_tracer": "absorption",
                "secondary_tracer": "emission",
            },
        },
    }

    out_json = OUTPUT_PATH / f"step_{STEP_NUM}_{STEP_NAME}.json"
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print_status(f"  Output: {out_json}", "INFO")
    return result


if __name__ == "__main__":
    run()
