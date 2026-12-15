#!/usr/bin/env python3
"""Step 137: Transfer dust rank predictions to a held-out survey.

Use within-survey dust midranks because UNCOVER optical depths and
LePHARE reddening have different physical scales and template grids.
Every model fits the same training galaxies and predicts the held-out
survey without fitting any parameter to that survey.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # Repository root
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.logger import TEPLogger, set_step_logger  # Centralised logging
from scripts.utils.tep_model import compute_ml_response_self_consistent, high_redshift_sps_exponent
from scripts.utils.p_value_utils import safe_json_default  # JSON serialiser for numpy types

STEP_NUM = "137"  # Pipeline step number
STEP_NAME = "cross_survey_generalization"  # Used in log / output filenames

LOGS_PATH = PROJECT_ROOT / "logs"  # Log directory
OUTPUT_PATH = PROJECT_ROOT / "results" / "outputs"  # JSON output directory
INTERIM_PATH = PROJECT_ROOT / "results" / "interim"  # Pre-processed intermediate products
DATA_INTERIM_PATH = PROJECT_ROOT / "data" / "interim"  # Processed catalogue products

for p in [LOGS_PATH, OUTPUT_PATH]:
    p.mkdir(parents=True, exist_ok=True)

logger = TEPLogger(
    f"step_{STEP_NUM}",
    log_file_path=LOGS_PATH / f"step_{STEP_NUM}_{STEP_NAME}.log",
)  # Step-specific logger
set_step_logger(logger)

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ── Utility functions ────────────────────────────────────────────────────────

def ols_fit(X, y):
    """Fit OLS with intercept. Returns beta."""
    X_i = np.column_stack([np.ones(len(X)), X])
    beta = np.linalg.lstsq(X_i, y, rcond=None)[0]
    return beta


def ols_predict(X, beta):
    """Predict using OLS beta."""
    X_i = np.column_stack([np.ones(len(X)), X])
    return X_i @ beta


# ── Data Loading ─────────────────────────────────────────────────────────────

def load_survey_generic(name, path, z_col, mass_col, dust_col, z_min=8.0, z_max=10.5, mass_min=8.0):
    """Load a survey dataset and compute TEP quantities."""
    df = pd.read_csv(path)
    df["z"] = df[z_col].astype(float)
    df["log_Mstar"] = df[mass_col].astype(float)
    df["dust"] = df[dust_col].astype(float)
    df = df[(df["z"] >= z_min) & (df["z"] <= z_max) & (df["log_Mstar"] >= mass_min)].copy()
    df = df.dropna(subset=["z", "log_Mstar", "dust"])

    z = df["z"].to_numpy()
    mass = df["log_Mstar"].to_numpy()
    df["ml_response"], _ = compute_ml_response_self_consistent(
        mass, z, n_sps=high_redshift_sps_exponent(z)
    )
    df["survey"] = name
    logger.info(f"  {name}: loaded {len(df)} galaxies (z>={z_min})")
    return df


def load_all_surveys():
    """Load UNCOVER (z>8), CEERS, and COSMOS-Web."""
    surveys = {}

    uncover_path = INTERIM_PATH / "step_002_uncover_full_sample_tep.csv"
    if uncover_path.exists():
        df_u = pd.read_csv(uncover_path)
        df_u["z"] = df_u["z_phot"].astype(float)
        df_u = df_u[(df_u["z"] >= 8.0) & (df_u["z"] <= 10.5) & (df_u["log_Mstar"] >= 8.0)].copy()
        df_u = df_u.dropna(subset=["z", "log_Mstar", "dust"])
        df_u["survey"] = "UNCOVER"
        logger.info(f"  UNCOVER z>8: loaded {len(df_u)} galaxies")
        surveys["UNCOVER"] = df_u

    ceers_path = DATA_INTERIM_PATH / "ceers_z8_sample.csv"
    if ceers_path.exists():
        surveys["CEERS"] = load_survey_generic("CEERS", ceers_path, "z_phot", "log_Mstar", "dust")

    cosmo_path = DATA_INTERIM_PATH / "cosmosweb_z8_sample.csv"
    if cosmo_path.exists():
        surveys["COSMOS-Web"] = load_survey_generic("COSMOS-Web", cosmo_path, "z_phot", "log_Mstar", "dust")

    return surveys


# ── Main Analysis ─────────────────────────────────────────────────────────────

def main():
    logger.info("=" * 70)
    logger.info("Step 137: Cross-Survey Generalization Test")
    logger.info("=" * 70)

    surveys = load_all_surveys()
    if len(surveys) < 2:
        raise ValueError("At least two surveys are required for held-out prediction")
    survey_names = list(surveys.keys())
    logger.info(f"Loaded {len(survey_names)} surveys: {survey_names}")

    def features(frame):
        mass = frame["log_Mstar"].to_numpy() - 9
        z = frame["z"].to_numpy() - 8
        linear = np.column_stack([mass, z])
        return {
            "linear": linear,
            "bilinear": np.column_stack([linear, mass * z]),
            "tep_augmented": np.column_stack([linear, np.log10(frame["ml_response"])]),
        }

    for frame in surveys.values():
        frame["dust_rank"] = (rankdata(frame["dust"]) - 0.5) / len(frame)

    results = {
        "step": "137",
        "description": "Leave-one-survey-out prediction of within-survey attenuation rank.",
        "leave_one_out": [],
    }
    for held_out, test in surveys.items():
        train = pd.concat([frame for name, frame in surveys.items() if name != held_out])
        x_train, x_test = features(train), features(test)
        scores = {}
        for model in x_train:
            beta = ols_fit(x_train[model], train["dust_rank"].to_numpy())
            prediction = ols_predict(x_test[model], beta)
            scores[model] = float(spearmanr(test["dust_rank"], prediction).statistic)
        delta = scores["tep_augmented"] - scores["bilinear"]
        results["leave_one_out"].append({
            "test_survey": held_out, "n_test": len(test), "n_train": len(train),
            "rho_held_out": scores, "tep_minus_bilinear_rho": delta,
        })
        logger.info(f"{held_out} (N={len(test)}): {scores}, TEP minus bilinear={delta:+.3f}")
    deltas = [r["tep_minus_bilinear_rho"] for r in results["leave_one_out"]]
    results["summary"] = {
        "n_tests": len(deltas), "tep_augmented_rho_wins": sum(d > 0 for d in deltas),
        "mean_tep_minus_bilinear_rho": float(np.mean(deltas)),
        "interpretation": "This tests transfer of dust ordering. Absolute attenuation calibration is survey dependent.",
    }

    # Save
    out_path = OUTPUT_PATH / f"step_{STEP_NUM}_{STEP_NAME}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=safe_json_default)
    logger.info(f"\nResults saved to {out_path}")

    return results


if __name__ == "__main__":
    main()
