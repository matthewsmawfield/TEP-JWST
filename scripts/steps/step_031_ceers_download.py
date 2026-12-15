#!/usr/bin/env python3
# Estimated runtime from last full canonical run (2026-03-09 15:52 UTC; full pipeline 32m18s): 0.4s.
"""
TEP-JWST Step 31: CEERS Data Download and Processing

Downloads the CEERS DR1 photometric catalog from the Texas Advanced Computing
Center and processes it for TEP analysis.

Data source: Cox et al. (2025) - The CEERS Photometric and Physical Parameter Catalog
URL: https://web.corral.tacc.utexas.edu/ceersdata/DR1/Catalog/ceers_cat_v1.0.fits.gz

Author: Matthew L. Smawfield
Date: January 2026
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # Repository root
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.logger import TEPLogger, set_step_logger, print_status  # Centralised logging (severity levels: DEBUG/INFO/WARNING/ERROR/SUCCESS)
from scripts.utils.downloader import smart_download  # Robust HTTP download utility with integrity checking and resume capability

STEP_NUM = "031"  # Pipeline step number (sequential 001-176)
STEP_NAME = "ceers_download"  # CEERS data download: retrieves DR1 photometric catalog (Cox et al. 2025) from TACC

DATA_PATH = PROJECT_ROOT / "data" / "raw"  # Raw catalogue directory (external datasets from Zenodo/MAST/TACC)
INTERIM_PATH = PROJECT_ROOT / "data" / "interim"  # Processed intermediate products (CSV format for downstream steps)
LOGS_PATH = PROJECT_ROOT / "logs"  # Log directory (one plain-text log per step for debugging traceability)
OUTPUT_PATH = PROJECT_ROOT / "results" / "outputs"  # JSON output directory (machine-readable statistical results)

for p in [DATA_PATH, INTERIM_PATH, LOGS_PATH]:
    p.mkdir(parents=True, exist_ok=True)  # Create directory tree if missing; exist_ok=True allows safe re-runs

logger = TEPLogger(f"step_{STEP_NUM}", log_file_path=LOGS_PATH / f"step_{STEP_NUM}_{STEP_NAME}.log")  # Step-specific logger (isolated per-step logging for traceability)
set_step_logger(logger)  # Register as global step logger so print_status() routes to this step's log

# CEERS DR1 photometric catalog (Cox et al. 2025) – ~120 MB compressed FITS
CEERS_CATALOG_URL = "https://web.corral.tacc.utexas.edu/ceersdata/DR1/Catalog/ceers_cat_v1.0.fits.gz"
CEERS_CATALOG_FILE = DATA_PATH / "ceers_cat_v1.0.fits.gz"
DUST_SOURCE = "LePHARE E(B-V) at best fit"


def download_ceers_catalog():
    """Download CEERS DR1 catalog if not already present."""
    return smart_download(
        url=CEERS_CATALOG_URL,
        dest=CEERS_CATALOG_FILE,
        min_size_mb=100,
        logger=logger,
    )


def process_ceers_catalog(force=False):
    """Process CEERS catalog and extract z>8 sample.
    
    Args:
        force: If True, reprocess even if output files exist.
    """
    from astropy.table import Table
    import pandas as pd
    import numpy as np
    
    # Check if outputs already exist (backfill)
    z8_file = INTERIM_PATH / "ceers_z8_sample.csv"
    highz_file = INTERIM_PATH / "ceers_highz_sample.csv"
    
    if not force and z8_file.exists() and highz_file.exists():
        # Verify files have content
        try:
            z8_df = pd.read_csv(z8_file)
            highz_df = pd.read_csv(highz_file)
            if all(
                not cached.empty and 'dust_source' in cached
                and cached['dust_source'].eq(DUST_SOURCE).all()
                for cached in (z8_df, highz_df)
            ):
                print_status(f"\nCEERS processed data already exists:", "INFO")
                print_status(f"  High-z sample (z > 4): N = {len(highz_df)}", "INFO")
                print_status(f"  z > 8 sample: N = {len(z8_df)}", "INFO")
                return len(z8_df)
        except Exception as e:
            print_status(f"WARNING: Could not read cached CEERS data: {e}", "WARNING")
    
    print_status("\nProcessing CEERS catalog...", "INFO")
    
    # Load catalog
    tab = Table.read(CEERS_CATALOG_FILE)
    print_status(f"Total sources: {len(tab)}", "INFO")
    
    # Use one SED fitter throughout. The local DR1 Dense Basis DB_AV
    # values include negatives outside the published [0, 4] fitting prior.
    # Keep valid zero-valued LePHARE entries and record the native units.
    columns = {
        'NUMBER': 'id',
        'RA': 'ra',
        'DEC': 'dec',
        'LP_Z_MED': 'z_phot',
        'LP_Z_BEST': 'z_best',
        'LP_Z_MED68_LOW': 'z_16',
        'LP_Z_MED68_HIGH': 'z_84',
        'LP_MASS_MED': 'log_Mstar',
        'LP_SFR_MED': 'sfr',
        'LP_EBV_BEST': 'dust',
    }
    df = tab[list(columns) + ['STAR_FLAG', 'BAD_REGION_FLAG']].to_pandas()
    df = df.rename(columns=columns)
    good_region = (df['STAR_FLAG'] == 0) & (df['BAD_REGION_FLAG'] == 0)
    use = (
        good_region & df['z_phot'].between(4, 12)
        & np.isfinite(df['log_Mstar']) & (df['log_Mstar'] > 6)
        & np.isfinite(df['dust']) & (df['dust'] >= 0)
    )
    highz = df.loc[use, list(columns.values())].copy()
    highz['dust_source'] = DUST_SOURCE
    z8 = highz.loc[highz['z_phot'] >= 8]
    highz.to_csv(highz_file, index=False)
    z8.to_csv(z8_file, index=False)
    print_status(f"Saved {len(highz)} high-z rows and {len(z8)} at z >= 8", "INFO")

    if len(z8) > 0:
        print_status(f"\nz > 8 sample statistics:", "INFO")
        print_status(f"  z range: {z8['z_phot'].min():.2f} - {z8['z_phot'].max():.2f}", "INFO")
        print_status(f"  log(M*) range: {z8['log_Mstar'].min():.2f} - {z8['log_Mstar'].max():.2f}", "INFO")
        print_status(f"  E(B-V) range: {z8['dust'].min():.2f} - {z8['dust'].max():.2f}", "INFO")
    
    return len(z8)


def main():
    print_status("=" * 70, "INFO")
    print_status("STEP 34: CEERS Data Download and Processing", "INFO")
    print_status("=" * 70, "INFO")
    print_status("", "INFO")
    
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    # Download catalog
    success = download_ceers_catalog()
    if not success:
        print_status("\nERROR: Failed to download CEERS catalog", "INFO")
        status = {"status": "skipped", "reason": "CEERS catalog download failed or not available"}
        with open(OUTPUT_PATH / f"step_{STEP_NUM}_{STEP_NAME}.json", "w") as _f:
            json.dump(status, _f, indent=2)
        return
    
    # Process catalog
    n_z8 = process_ceers_catalog()
    
    print_status("", "INFO")
    print_status(f"Step {STEP_NUM} complete.", "INFO")
    print_status(f"CEERS z > 8 sample ready for analysis: N = {n_z8}", "INFO")
    status = {"status": "complete", "n_z8": n_z8, "catalog": "CEERS DR1", "dust_source": DUST_SOURCE}
    with open(OUTPUT_PATH / f"step_{STEP_NUM}_{STEP_NAME}.json", "w") as _f:
        json.dump(status, _f, indent=2)


if __name__ == "__main__":
    main()
