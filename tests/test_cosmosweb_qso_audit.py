import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DIAG_COLS = ["zpdf_med", "zpdf_l68", "zpdf_u68", "zp_agn", "chi2_best", "chi2_agn"]


def test_cosmosweb_clean_galaxy_and_qso_audit_tables():
    z8 = pd.read_csv(ROOT / "data/interim/cosmosweb_z8_sample.csv")
    z8_qso = pd.read_csv(ROOT / "data/interim/cosmosweb_z8_qso_excluded.csv")
    highz = pd.read_csv(ROOT / "data/interim/cosmosweb_highz_sample.csv")
    highz_qso = pd.read_csv(ROOT / "data/interim/cosmosweb_highz_qso_excluded.csv")

    assert len(z8) == 2511
    assert len(z8_qso) == 95
    assert len(highz) == 49462
    assert len(highz_qso) == 684

    for df in (z8, highz):
        assert (df["source_type"] == 0).all()
        for col in DIAG_COLS:
            assert col in df.columns

    for df in (z8_qso, highz_qso):
        assert (df["source_type"] == 2).all()
        for col in DIAG_COLS:
            assert col in df.columns

    assert np.allclose(z8_qso["z_phot"], z8_qso["zp_agn"], atol=1e-6)
    med_dz = float(np.median(z8_qso["z_phot"] - z8_qso["zpdf_med"]))
    assert abs(med_dz - 6.7305) < 1e-3


def test_step033_034_081_json_consistency():
    s33 = json.loads((ROOT / "results/outputs/step_033_cosmosweb_download.json").read_text())
    s34 = json.loads((ROOT / "results/outputs/step_034_cosmosweb_replication.json").read_text())
    s81 = json.loads((ROOT / "results/outputs/step_081_survey_cross_correlation.json").read_text())

    assert s33["n_z8"] == 2511
    assert s33["n_z8_qso_excluded"] == 95
    assert s33["qso_z8_audit"]["n_zfinal_eq_zp_agn"] == 95
    assert "warn_flag" in s33["photometry_extension_note"]

    assert s34["cosmosweb_n"] == 2511
    assert abs(s34["mass_dust"]["rho"] - 0.72407) < 1e-4
    assert abs(s34["gamma_dust"]["rho_raw"] - 0.73959) < 1e-4
    assert abs(s34["teff_dust"]["rho"] - 0.70903) < 1e-4
    assert s34["qso_exclusion_audit"]["n_qso_excluded"] == 95

    assert s81["survey_correlations"]["COSMOS-Web"]["n"] == 2511
    assert abs(s81["survey_correlations"]["COSMOS-Web"]["rho"] - 0.73959) < 1e-4
    assert s81["meta_analysis"]["n_total"] == 2976
    assert abs(s81["meta_analysis"]["rho_combined"] - 0.72207) < 1e-4
    assert abs(s81["heterogeneity"]["Q"] - 25.031) < 0.05
    assert abs(s81["time_tests"]["COSMOS-Web"]["dust_positive_only"]["threshold_test"]["ratio"] - 3.9006) < 0.01
    assert s81["cosmosweb_qso_exclusion_audit"]["n_qso_excluded"] == 95


def test_manuscript_and_readme_no_stale_precut_counts():
    readme = (ROOT / "README.md").read_text()
    index_html = (ROOT / "site/index.html").read_text()
    results_html = (ROOT / "site/components/4_results.html").read_text()
    assert "3{,}071" not in readme and "3,071" not in readme
    assert "0.694" not in readme and "0.682" not in readme
    assert "3,071" not in index_html
    assert "2,976" in index_html
    assert "3.90" in results_html
    assert "1.58" not in results_html
