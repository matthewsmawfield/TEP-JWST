#!/usr/bin/env python3
# Estimated runtime from last full canonical run (2026-03-09 15:52 UTC; full pipeline 32m18s): 0.7s.
"""Step 119: subgroup diagnostics of a fixed photometric predictor.

The legacy filename is retained for pipeline compatibility. There is no
model fitting in this step. Step 137 tests predictive survey transfer.
"""

import json
import numpy as np
import sys
from pathlib import Path
from scipy import stats
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # Repository root
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.logger import TEPLogger, set_step_logger, print_status  # Centralised logging (severity levels: DEBUG/INFO/WARNING/ERROR/SUCCESS)
from scripts.utils.p_value_utils import format_p_value, safe_json_default  # Safe p-value formatting (prevents floating-point underflow at p < 1e-300) & JSON serialiser for numpy types
from scripts.utils.tep_model import compute_ml_response_self_consistent, high_redshift_sps_exponent

STEP_NUM  = "119"  # Pipeline step number (sequential 001-176)
STEP_NAME = "blind_validation"  # Blind validation: time-split and field-split cross-validation testing TEP signature generalization to held-out data (train z<6/test z>6, UNCOVER/CEERS/COSMOS-Web field-blind)
LOGS_PATH = PROJECT_ROOT / "logs"  # Log directory (one plain-text log per step for debugging traceability)
LOGS_PATH.mkdir(parents=True, exist_ok=True)  # Create directory tree if missing; exist_ok=True allows safe re-runs

logger = TEPLogger(f"step_{STEP_NUM}", log_file_path=LOGS_PATH / f"step_{STEP_NUM}_{STEP_NAME}.log")  # Step-specific logger (isolated per-step logging for traceability)
set_step_logger(logger)  # Register as global step logger so print_status() routes to this step's log

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"  # JSON output directory
INTERIM_DIR = PROJECT_ROOT / "results" / "interim"  # Pre-processed intermediate products
DATA_DIR = PROJECT_ROOT / "data" / "interim"  # Processed catalogue products


def load_real_surveys():
    """
    Load REAL survey data from the pipeline's data files.
    Returns dict of {survey_name: DataFrame} with columns:
    z, log_Mstar, dust, gamma_t, ra, dec (where available).
    """
    surveys = {}

    # --- UNCOVER (full sample with TEP columns from step_02) ---
    uncover_path = INTERIM_DIR / "step_002_uncover_full_sample_tep.csv"
    if uncover_path.exists():
        df = pd.read_csv(uncover_path)
        df = df.rename(columns={'z_phot': 'z'})
        df = df.dropna(subset=['z', 'log_Mstar', 'dust', 'gamma_t'])
        surveys['UNCOVER'] = df
        print_status(f"  UNCOVER: {len(df)} galaxies loaded (real data)", "INFO")
    else:
        print_status(f"  WARNING: UNCOVER data not found at {uncover_path}", "WARNING")

    # --- CEERS z>8 sample ---
    ceers_path = DATA_DIR / "ceers_z8_sample.csv"
    if ceers_path.exists():
        df = pd.read_csv(ceers_path)
        df = df.rename(columns={'z_phot': 'z'})
        df = df.dropna(subset=['z', 'log_Mstar', 'dust'])
        z = df['z'].to_numpy()
        df['gamma_t'], _ = compute_ml_response_self_consistent(
            df['log_Mstar'].to_numpy(), z, n_sps=high_redshift_sps_exponent(z)
        )
        surveys['CEERS'] = df
        print_status(f"  CEERS: {len(df)} galaxies loaded (real data)", "INFO")
    else:
        print_status(f"  WARNING: CEERS data not found at {ceers_path}", "WARNING")

    # --- COSMOS-Web z>8 sample ---
    cw_path = DATA_DIR / "cosmosweb_z8_sample.csv"
    if cw_path.exists():
        df = pd.read_csv(cw_path)
        df = df.rename(columns={'z_phot': 'z'})
        df = df.dropna(subset=['z', 'log_Mstar', 'dust'])
        z = df['z'].to_numpy()
        df['gamma_t'], _ = compute_ml_response_self_consistent(
            df['log_Mstar'].to_numpy(), z, n_sps=high_redshift_sps_exponent(z)
        )
        surveys['COSMOS-Web'] = df
        print_status(f"  COSMOS-Web: {len(df)} galaxies loaded (real data)", "INFO")
    else:
        print_status(f"  WARNING: COSMOS-Web data not found at {cw_path}", "WARNING")

    return surveys


def compute_dust_gamma_correlation(df, z_min=8.0):
    """Compute dust-gamma_t Spearman correlation for z > z_min sample."""
    mask = df['z'] > z_min
    if mask.sum() < 10:
        return np.nan, np.nan, int(mask.sum())

    rho, p = stats.spearmanr(df.loc[mask, 'gamma_t'], df.loc[mask, 'dust'])
    return float(rho), float(p), int(mask.sum())


def run_analysis():
    print_status("STEP 119: Fixed-response subgroup checks", "TITLE")
    results = {}
    for name, frame in load_real_surveys().items():
        highz = frame.loc[frame['z'] > 8].sort_values('z')
        boundary = int(len(highz) * .6)
        groups = {
            'all': highz,
            'lower_redshift_60_percent': highz.iloc[:boundary],
            'upper_redshift_40_percent': highz.iloc[boundary:],
        }
        if 'ra' in highz:
            with_ra = highz.loc[highz['ra'].notna()]
            middle = with_ra['ra'].median()
            groups['lower_ra'] = with_ra.loc[with_ra['ra'] < middle]
            groups['upper_ra'] = with_ra.loc[with_ra['ra'] >= middle]
        scores = {}
        for label, group in groups.items():
            rho, p, n = compute_dust_gamma_correlation(group)
            scores[label] = {
                'n': n, 'rho': rho if np.isfinite(rho) else None,
                'p': format_p_value(p) if np.isfinite(p) else None,
            }
        results[name] = scores
        print_status(f"{name}: {scores}")
    output = {
        'step': 119,
        'description': 'Descriptive survey, redshift and RA splits with fixed response parameters.',
        'results': results,
    }
    target = RESULTS_DIR / "step_119_blind_validation.json"
    target.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    return output


if __name__ == "__main__":
    run_analysis()
