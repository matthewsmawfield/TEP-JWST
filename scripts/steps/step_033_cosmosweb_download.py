#!/usr/bin/env python3
# Estimated runtime from last full canonical run (2026-03-09 15:52 UTC; full pipeline 32m18s): 0.4s.
"""
TEP-JWST Step 33: COSMOS-Web Data Download and Processing

Downloads the COSMOS-Web DR1 LePhare catalog with physical parameters
and processes it for TEP analysis.

Data source: Shuntov et al. (2025) - COSMOS2025 catalog
URL: https://cosmos2025.iap.fr/

Author: Matthew L. Smawfield
Date: January 2026
"""

import json
import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # Repository root
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.logger import TEPLogger, set_step_logger, print_status  # Centralised logging (severity levels: DEBUG/INFO/WARNING/ERROR/SUCCESS)
from scripts.utils.p_value_utils import format_p_value  # Safe p-value formatting (prevents floating-point underflow at p < 1e-300)
from scripts.utils.downloader import smart_download  # Robust HTTP download utility with integrity checking, resume capability, and authentication support

STEP_NUM = "033"  # Pipeline step number (sequential 001-176)
STEP_NAME = "cosmosweb_download"  # COSMOS-Web download: retrieves DR1 LePhare catalog (Shuntov et al. 2025) from IAP server

DATA_PATH = PROJECT_ROOT / "data" / "raw"  # Raw catalogue directory (external datasets from Zenodo/MAST/TACC/IAP)
INTERIM_PATH = PROJECT_ROOT / "data" / "interim"  # Processed intermediate products (CSV format for downstream steps)
LOGS_PATH = PROJECT_ROOT / "logs"  # Log directory (one plain-text log per step for debugging traceability)
OUTPUT_PATH = PROJECT_ROOT / "results" / "outputs"  # JSON output directory (machine-readable statistical results)

for p in [DATA_PATH, INTERIM_PATH, LOGS_PATH]:
    p.mkdir(parents=True, exist_ok=True)  # Create directory tree if missing; exist_ok=True allows safe re-runs

logger = TEPLogger(f"step_{STEP_NUM}", log_file_path=LOGS_PATH / f"step_{STEP_NUM}_{STEP_NAME}.log")  # Step-specific logger (isolated per-step logging for traceability)
set_step_logger(logger)  # Register as global step logger so print_status() routes to this step's log

# COSMOS-Web DR1 catalog (Shuntov et al. 2025 / COSMOS2025) – requires authentication
COSMOSWEB_BASE_URL = "https://cosmos2025.iap.fr/data/catalog"
COSMOSWEB_LEPHARE_FILE = DATA_PATH / "COSMOSWeb_mastercatalog_v1_lephare.fits"  # LePhare SED-fit catalog
COSMOSWEB_CIGALE_FILE = DATA_PATH / "COSMOSWeb_mastercatalog_v1_cigale.fits"  # CIGALE SED-fit catalog


def download_cosmosweb_catalog():
    """Download COSMOS-Web LePhare catalog if not already present."""
    if COSMOSWEB_LEPHARE_FILE.exists() and COSMOSWEB_LEPHARE_FILE.stat().st_size / 1e6 >= 200:
        print_status(f"Using existing local catalog: {COSMOSWEB_LEPHARE_FILE.name}", "INFO")
        return True

    username = os.environ.get('COSMOS_USER')
    password = os.environ.get('COSMOS_PASS')

    if not username or not password:
        print_status("COSMOS-Web download requires credentials.", "INFO")
        print_status("Set environment variables COSMOS_USER and COSMOS_PASS, or download manually.", "INFO")
        print_status(f"  Manual: curl -u USER:PASS -L -o {COSMOSWEB_LEPHARE_FILE} {COSMOSWEB_BASE_URL}/COSMOSWeb_mastercatalog_v1_lephare.fits", "INFO")
        return False

    url = f"{COSMOSWEB_BASE_URL}/COSMOSWeb_mastercatalog_v1_lephare.fits"
    return smart_download(
        url=url,
        dest=COSMOSWEB_LEPHARE_FILE,
        min_size_mb=200,
        auth=(username, password),
        logger=logger,
    )


DIAGNOSTIC_COLUMNS = [
    "zpdf_med",
    "zpdf_l68",
    "zpdf_u68",
    "zp_agn",
    "chi2_best",
    "chi2_agn",
]


def select_galaxies(frame):
    """Use LePHARE galaxy classification (type == 0) before interpreting galaxy properties."""
    if 'type' not in frame.columns:
        raise ValueError('COSMOS-Web source classification is required for galaxy extraction')
    result = frame.loc[frame['type'].eq(0)].copy()
    result['source_type'] = 0
    return result


def select_excluded_qso(frame):
    """Archive LePHARE QSO-class rows (type == 2) separately rather than discarding silently."""
    if 'type' not in frame.columns:
        raise ValueError('COSMOS-Web source classification is required for QSO audit extraction')
    result = frame.loc[frame['type'].eq(2)].copy()
    result['source_type'] = 2
    return result


def _summarize_qso_audit(qso_df, gal_df):
    """Compute transparent diagnostic statistics for excluded LePHARE type == 2 QSO rows."""
    import numpy as np
    from scipy import stats

    audit = {
        "n_qso_excluded": int(len(qso_df)),
        "n_galaxy_retained": int(len(gal_df)),
        "n_total_before_type_cut": int(len(qso_df) + len(gal_df)),
    }
    if len(qso_df) == 0:
        return audit

    if "zp_agn" in qso_df.columns:
        diff_agn = np.abs(qso_df["z_phot"].to_numpy(dtype=float) - qso_df["zp_agn"].to_numpy(dtype=float))
        audit["n_zfinal_eq_zp_agn"] = int(np.sum(np.isfinite(diff_agn) & (diff_agn < 1e-6)))
        audit["max_abs_zfinal_minus_zp_agn"] = float(np.nanmax(diff_agn))
    if "zpdf_med" in qso_df.columns:
        dz = qso_df["z_phot"].to_numpy(dtype=float) - qso_df["zpdf_med"].to_numpy(dtype=float)
        dz_fin = dz[np.isfinite(dz)]
        if len(dz_fin) > 0:
            audit["median_zfinal_minus_zpdf_med"] = float(np.median(dz_fin))
            audit["p10_zfinal_minus_zpdf_med"] = float(np.percentile(dz_fin, 10))
            audit["p90_zfinal_minus_zpdf_med"] = float(np.percentile(dz_fin, 90))

    audit["mean_log_Mstar_qso"] = float(qso_df["log_Mstar"].mean())
    audit["mean_log_Mstar_galaxy"] = float(gal_df["log_Mstar"].mean()) if len(gal_df) > 0 else None
    if "dust" in qso_df.columns:
        audit["mean_dust_qso"] = float(qso_df["dust"].mean())
        audit["mean_dust_galaxy"] = float(gal_df["dust"].mean()) if len(gal_df) > 0 else None
        if len(qso_df) >= 5:
            rho_q, p_q = stats.spearmanr(qso_df["log_Mstar"], qso_df["dust"])
            audit["spearman_mass_dust_qso_rho"] = float(rho_q)
            audit["spearman_mass_dust_qso_p"] = float(p_q)
    return audit


def process_cosmosweb_catalog(force=False):
    """Process COSMOS-Web catalog, retain LePHARE diagnostics, and archive excluded QSOs."""
    from astropy.table import Table
    import pandas as pd
    import numpy as np

    z8_file = INTERIM_PATH / "cosmosweb_z8_sample.csv"
    highz_file = INTERIM_PATH / "cosmosweb_highz_sample.csv"
    z8_qso_file = INTERIM_PATH / "cosmosweb_z8_qso_excluded.csv"
    highz_qso_file = INTERIM_PATH / "cosmosweb_highz_qso_excluded.csv"

    required_cols = {"z_phot", "log_Mstar", "source_type", "dust", *DIAGNOSTIC_COLUMNS}
    if (not force and z8_file.exists() and highz_file.exists()
            and z8_qso_file.exists() and highz_qso_file.exists()):
        try:
            z8_df = pd.read_csv(z8_file)
            highz_df = pd.read_csv(highz_file)
            z8_qso_df = pd.read_csv(z8_qso_file)
            highz_qso_df = pd.read_csv(highz_qso_file)
            if (len(z8_df) > 0 and len(highz_df) > 0
                    and all(required_cols.issubset(frame.columns) and frame['source_type'].eq(0).all()
                            for frame in (z8_df, highz_df))
                    and all(required_cols.issubset(frame.columns) and frame['source_type'].eq(2).all()
                            for frame in (z8_qso_df, highz_qso_df) if len(frame) > 0)):
                print_status("\nCOSMOS-Web processed data already exists with diagnostics & QSO audit:", "INFO")
                print_status(f"  High-z galaxy sample (z > 4, type=0): N = {len(highz_df)}", "INFO")
                print_status(f"  z > 8 galaxy sample (type=0): N = {len(z8_df)}", "INFO")
                print_status(f"  z > 8 excluded QSO audit (type=2): N = {len(z8_qso_df)}", "INFO")
                return {
                    "n_z8": int(len(z8_df)),
                    "n_highz": int(len(highz_df)),
                    "n_z8_qso_excluded": int(len(z8_qso_df)),
                    "n_highz_qso_excluded": int(len(highz_qso_df)),
                    "qso_z8_audit": _summarize_qso_audit(z8_qso_df, z8_df),
                    "qso_highz_audit": _summarize_qso_audit(highz_qso_df, highz_df),
                    "retained_columns": list(z8_df.columns),
                    "audit_files": {
                        "z8_qso_excluded": str(z8_qso_file.relative_to(PROJECT_ROOT)),
                        "highz_qso_excluded": str(highz_qso_file.relative_to(PROJECT_ROOT)),
                    },
                }
        except Exception as e:
            print_status(f"WARNING: Could not read cached COSMOS-Web data: {e}", "INFO")

    if not COSMOSWEB_LEPHARE_FILE.exists():
        print_status("ERROR: COSMOS-Web catalog not found. Run download first.", "INFO")
        return {"n_z8": 0}

    print_status("\nProcessing COSMOS-Web catalog...", "INFO")

    # Load catalog
    tab = Table.read(COSMOSWEB_LEPHARE_FILE)
    print_status(f"Total sources: {len(tab)}", "INFO")
    print_status(f"Columns: {tab.colnames[:20]}...", "INFO")

    # Filter to 1D columns
    names = [name for name in tab.colnames if len(tab[name].shape) <= 1]
    tab_1d = tab[names]
    df_all = tab_1d.to_pandas()

    counts = {str(k): int(v) for k, v in df_all['type'].value_counts(dropna=False).to_dict().items()} if 'type' in df_all else {}
    print_status(f"Catalogue class counts: {counts}", "INFO")

    # Identify best columns for z, mass, dust (COSMOS-Web: zfinal, mass_med, ebv_minchi2)
    z_col = next((c for c in ['zfinal', 'zpdf_med', 'zPDF', 'z_phot', 'ZPHOT', 'z_best', 'Z_BEST', 'redshift'] if c in df_all.columns), None)
    mass_col = next((c for c in ['mass_med', 'mass_minchi2', 'MASS_MED', 'MASS_BEST', 'mass', 'log_mass', 'MASS'] if c in df_all.columns), None)
    dust_col = next((c for c in ['ebv_minchi2', 'EBV_BEST', 'EBV_MED', 'AV_BEST', 'AV', 'ebv', 'dust'] if c in df_all.columns), None)

    print_status(f"\nUsing columns: z={z_col}, mass={mass_col}, dust={dust_col}", "INFO")
    if z_col is None or mass_col is None:
        print_status("ERROR: Could not identify required columns", "INFO")
        return {"n_z8": 0}

    df_all = df_all.rename(columns={z_col: 'z_phot', mass_col: 'log_Mstar'})
    if dust_col:
        df_all = df_all.rename(columns={dust_col: 'dust'})
    if df_all['log_Mstar'].median() > 100:
        df_all['log_Mstar'] = np.log10(df_all['log_Mstar'])

    # Separate primary type == 0 galaxies and excluded type == 2 QSO audit rows
    df_gal = select_galaxies(df_all)
    df_qso = select_excluded_qso(df_all)
    print_status(f"Selected type=0 galaxies: {len(df_gal)}; archived type=2 QSOs: {len(df_qso)}", "INFO")

    available_diag = [c for c in DIAGNOSTIC_COLUMNS if c in df_all.columns]
    cols_to_save = ['z_phot', 'log_Mstar', 'source_type']
    if 'dust' in df_all.columns:
        cols_to_save.append('dust')
    cols_to_save.extend(available_diag)

    def _extract_windows(frame):
        hz = frame[(frame['z_phot'] >= 4) & (frame['z_phot'] <= 12)].copy()
        hz = hz.dropna(subset=['log_Mstar'])
        hz = hz[hz['log_Mstar'] > 6]

        z8_sub = frame[(frame['z_phot'] >= 8) & (frame['z_phot'] <= 12)].copy()
        z8_sub = z8_sub.dropna(subset=['log_Mstar'])
        z8_sub = z8_sub[z8_sub['log_Mstar'] > 6]
        if 'dust' in z8_sub.columns:
            z8_sub = z8_sub[z8_sub['dust'] >= 0]
        return hz, z8_sub

    highz, z8 = _extract_windows(df_gal)
    highz_qso, z8_qso = _extract_windows(df_qso)

    highz[cols_to_save].to_csv(highz_file, index=False)
    z8[cols_to_save].to_csv(z8_file, index=False)
    highz_qso[cols_to_save].to_csv(highz_qso_file, index=False)
    z8_qso[cols_to_save].to_csv(z8_qso_file, index=False)

    print_status(f"\nSaved high-z galaxy sample (z > 4, type=0): N = {len(highz)} to {highz_file.name}", "INFO")
    print_status(f"Saved z > 8 galaxy sample (type=0): N = {len(z8)} to {z8_file.name}", "INFO")
    print_status(f"Saved high-z excluded QSO audit (type=2): N = {len(highz_qso)} to {highz_qso_file.name}", "INFO")
    print_status(f"Saved z > 8 excluded QSO audit (type=2): N = {len(z8_qso)} to {z8_qso_file.name}", "INFO")

    qso_z8_audit = _summarize_qso_audit(z8_qso, z8)
    qso_highz_audit = _summarize_qso_audit(highz_qso, highz)

    if len(z8) > 0:
        print_status(f"\nz > 8 galaxy sample statistics (type == 0):", "INFO")
        print_status(f"  z range: {z8['z_phot'].min():.2f} - {z8['z_phot'].max():.2f}", "INFO")
        print_status(f"  log(M*) range: {z8['log_Mstar'].min():.2f} - {z8['log_Mstar'].max():.2f}", "INFO")
        if 'dust' in z8.columns:
            print_status(f"  Dust range: {z8['dust'].min():.2f} - {z8['dust'].max():.2f}", "INFO")

    return {
        "n_z8": int(len(z8)),
        "n_highz": int(len(highz)),
        "n_z8_qso_excluded": int(len(z8_qso)),
        "n_highz_qso_excluded": int(len(highz_qso)),
        "catalog_type_counts": counts,
        "qso_z8_audit": qso_z8_audit,
        "qso_highz_audit": qso_highz_audit,
        "retained_columns": cols_to_save,
        "audit_files": {
            "z8_qso_excluded": str(z8_qso_file.relative_to(PROJECT_ROOT)),
            "highz_qso_excluded": str(highz_qso_file.relative_to(PROJECT_ROOT)),
        },
    }


def main():
    print_status("=" * 70, "INFO")
    print_status("STEP 33: COSMOS-Web Data Download and Processing", "INFO")
    print_status("=" * 70, "INFO")
    print_status("", "INFO")

    # Download catalog
    success = download_cosmosweb_catalog()
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    if not success:
        print_status("\nWARNING: Could not download COSMOS-Web catalog", "INFO")
        print_status("Skipping COSMOS-Web analysis.", "INFO")
        status = {"status": "skipped", "reason": "COSMOS-Web catalog download failed or not available"}
        with open(OUTPUT_PATH / f"step_{STEP_NUM}_{STEP_NAME}.json", "w") as _f:
            json.dump(status, _f, indent=2)
        return

    # Process catalog
    summary = process_cosmosweb_catalog()
    n_z8 = int(summary.get("n_z8", 0))

    print_status("", "INFO")
    print_status(f"Step {STEP_NUM} complete.", "INFO")
    if n_z8 > 0:
        print_status(f"COSMOS-Web z > 8 galaxy sample ready for analysis: N = {n_z8}", "INFO")
    else:
        print_status("No z > 8 sample extracted.", "INFO")
    status = {
        "status": "SUCCESS",
        "catalog": "COSMOS-Web DR1 LePhare",
        "galaxy_selection": "type == 0 (LePHARE galaxy class)",
        "photometry_extension_note": (
            "The local COSMOSWeb_mastercatalog_v1_lephare.fits file contains the LePHARE "
            "SED-fitting extension (type, zfinal, zpdf_*, zp_agn, chi2_*, mass_med, ebv_minchi2) "
            "and does not bundle the separate master photometry extension (warn_flag, flag_star_hsc). "
            "Selection therefore enforces LePHARE type == 0 and retains all LePHARE redshift/AGN diagnostics."
        ),
        **summary,
    }
    with open(OUTPUT_PATH / f"step_{STEP_NUM}_{STEP_NAME}.json", "w") as _f:
        json.dump(status, _f, indent=2)


if __name__ == "__main__":
    main()
