#!/usr/bin/env python3
# Estimated runtime from last full canonical run (2026-03-09 15:52 UTC; full pipeline 32m18s): 0.4s.
"""
Step 71 (legacy numbering 89): Historical FLRW BBN Compatibility Check

QUARANTINE NOTICE (Appendix A.1.7 / Rule 6):
This script is retained strictly as a historical compatibility check testing
whether a conformal scalar perturbation would remain invisible (< 1% shift)
inside a conventional radiation-dominated FLRW history. It is NOT the
canonical TEP early-universe cosmology (TEP rejects metric expansion and
the hot Big Bang singularity; the physical early-universe construction is
developed in TEP-TH and TEP-BBN). The JWST inference in Paper 12 does not
depend on primordial BBN.

Output:
- results/outputs/step_071_bbn_analysis.json
"""

import json
import numpy as np
from pathlib import Path
from datetime import datetime
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # Repository root
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.logger import TEPLogger, set_step_logger, print_status  # Centralised logging (severity levels: DEBUG/INFO/WARNING/ERROR/SUCCESS)

STEP_NUM  = "071"  # Pipeline step number (sequential 001-176)
STEP_NAME = "bbn_analysis"  # BBN analysis: validates TEP scalar-tensor modification preserves standard Big Bang Nucleosynthesis yields within 1% during radiation-dominated era (z ~ 10⁸-10⁹)
LOGS_PATH = PROJECT_ROOT / "logs"  # Log directory (one plain-text log per step for debugging traceability)
LOGS_PATH.mkdir(parents=True, exist_ok=True)  # Create directory tree if missing; exist_ok=True allows safe re-runs

logger = TEPLogger(f"step_{STEP_NUM}", log_file_path=LOGS_PATH / f"step_{STEP_NUM}_{STEP_NAME}.log")  # Step-specific logger (isolated per-step logging for traceability)
set_step_logger(logger)  # Register as global step logger so print_status() routes to this step's log
from scripts.utils.p_value_utils import safe_json_default  # JSON serialiser for numpy types (handles NaN, inf, float32)

# =============================================================================
# CONSTANTS & PARAMETERS
# =============================================================================

from core import constants as tep_const

# Physical constants (canonical reduced Planck mass from core.constants)
G_N = tep_const.G_NEWTON          # m^3 kg^-1 s^-2
c = tep_const.C_LIGHT             # m/s
M_Pl = tep_const.M_PL_REDUCED_GEV # GeV (reduced Planck mass = 2.435e18 GeV)
k_B = 8.617e-5                    # eV/K

# Cosmological parameters (Planck 2018)
H0 = 67.4  # km/s/Mpc
Omega_r = 9.24e-5  # Radiation density today
Omega_m = 0.315  # Matter density today
Omega_Lambda = 0.685  # Dark energy density today
T_CMB = 2.725  # K (CMB temperature today)

# BBN parameters
T_BBN_start = 1.0  # MeV (BBN begins)
T_BBN_end = 0.01  # MeV (BBN ends)
z_BBN_start = T_BBN_start * 1e6 / (k_B * T_CMB)  # ~ 4e9
z_BBN_end = T_BBN_end * 1e6 / (k_B * T_CMB)  # ~ 4e7

# TEP parameters
from scripts.utils.tep_model import KAPPA_GAL, ALPHA_PHOTON_BOUND, RHO_CRIT_G_CM3

kappa=KAPPA_GAL  # Coupling constant from Cepheids
rho_c_screening = RHO_CRIT_G_CM3  # g/cm^3 (critical screening density)

# =============================================================================
# PHYSICS FUNCTIONS
# =============================================================================

def hubble_standard(z):
    """Standard ΛCDM Hubble parameter."""
    return H0 * np.sqrt(Omega_r * (1 + z)**4 + Omega_m * (1 + z)**3 + Omega_Lambda)

def hubble_tep(z, alpha=ALPHA_PHOTON_BOUND):
    """
    TEP-modified Hubble parameter.
    
    During radiation domination (z >> z_eq ~ 3400), the scalar field
    is frozen because the trace of the stress-energy tensor vanishes
    for radiation (T^μ_μ = 0 for relativistic matter).
    
    The modification only becomes significant when matter dominates.
    
    Physics: G_eff only modifies the matter gravitational coupling.
    H^2 = (8πG/3)(ρ_r + (G_eff/G) × ρ_m + ρ_Λ)
    Radiation is NOT affected by the scalar coupling.
    """
    # Scalar field contribution (frozen during radiation era)
    # The effective coupling scales as (matter fraction)^2
    # matter_fraction ~ 0 at z ~ 10^9
    rho_r = Omega_r * (1 + z)**4
    rho_m = Omega_m * (1 + z)**3
    matter_fraction = rho_m / (rho_r + rho_m)
    
    # TEP modification to G_eff (only active when matter dominates).
    # Use the dimensionless photon/gravity-sector bound, not KAPPA_GAL.
    # KAPPA_GAL is a magnitude-sector response coefficient and cannot be
    # inserted into scalar-tensor expansion-rate formulas.
    delta_G = 2 * alpha**2 * matter_fraction**2  # Quadratic suppression in radiation era
    
    G_eff_ratio = 1 + delta_G
    
    # G_eff only modifies the matter term, not radiation or Lambda
    return H0 * np.sqrt(
        rho_r + G_eff_ratio * rho_m + Omega_Lambda
    )

def compute_bbn_deviation():
    """
    Compute the fractional deviation in expansion rate during BBN.
    
    BBN yields are sensitive to the expansion rate through:
    - Neutron freeze-out temperature (n/p ratio)
    - Nuclear reaction rates (D, He-3, He-4, Li-7 production)
    
    A 1% change in H(z) during BBN leads to ~1% change in He-4 mass fraction.
    """
    # Sample redshifts during BBN epoch
    z_bbn = np.logspace(np.log10(z_BBN_end), np.log10(z_BBN_start), 1000)
    
    H_std = hubble_standard(z_bbn)
    H_tep = hubble_tep(z_bbn)
    
    # Fractional deviation
    # Avoid division by zero if H_std is 0 (physically anomalous here but good practice)
    with np.errstate(divide='ignore', invalid='ignore'):
        delta_H = (H_tep - H_std) / H_std
    
    return {
        'z_range': [float(z_BBN_end), float(z_BBN_start)],
        'max_deviation': float(np.max(np.abs(delta_H))),
        'mean_deviation': float(np.mean(np.abs(delta_H))),
        'rms_deviation': float(np.sqrt(np.mean(delta_H**2))),
        'deviation_at_freeze_out': float(delta_H[np.argmin(np.abs(z_bbn - 1e9))]),  # T ~ 1 MeV
    }

def compute_helium_yield_shift(delta_H_mean):
    """
    Estimate the shift in primordial He-4 mass fraction.
    
    The He-4 yield Y_p ≈ 0.247 is sensitive to the expansion rate:
    dY_p/Y_p ≈ 0.4 * dH/H (from BBN theory)
    
    This is because faster expansion leads to earlier freeze-out,
    higher n/p ratio, and more He-4 production.
    """
    Y_p_standard = 0.247  # Planck 2018 + BBN
    sensitivity = 0.4  # dY_p/Y_p per dH/H
    
    delta_Y_p = Y_p_standard * sensitivity * delta_H_mean
    
    return {
        'Y_p_standard': Y_p_standard,
        'Y_p_tep': Y_p_standard + delta_Y_p,
        'delta_Y_p': float(delta_Y_p),
        'fractional_shift': float(delta_Y_p / Y_p_standard),
    }

def compute_deuterium_shift(delta_H_mean):
    """
    Estimate the shift in primordial deuterium abundance.
    
    D/H ≈ 2.5e-5 is more sensitive to expansion rate:
    d(D/H)/(D/H) ≈ -1.6 * dH/H (faster expansion = less D rejection)
    """
    DH_standard = 2.5e-5
    sensitivity = -1.6
    
    delta_DH = DH_standard * sensitivity * delta_H_mean
    
    return {
        'DH_standard': DH_standard,
        'DH_tep': DH_standard + delta_DH,
        'delta_DH': float(delta_DH),
        'fractional_shift': float(delta_DH / DH_standard),
    }

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Run the BBN compatibility analysis."""
    print_status("STEP 071: BBN Compatibility Analysis", "TITLE")
    print_status("Validating that TEP scalar-tensor modifications preserve BBN yields within 1%.", "INFO")
    print_status("")

    results = {
        'step': 89,
        'name': 'BBN Compatibility Analysis',
        'timestamp': datetime.now().isoformat(),
        'parameters': {
            'KAPPA_GAL': KAPPA_GAL,
            'H0': H0,
            'Omega_r': Omega_r,
            'Omega_m': Omega_m,
            'T_BBN_start_MeV': T_BBN_start,
            'T_BBN_end_MeV': T_BBN_end,
        }
    }

    # Compute expansion rate deviation
    print_status("1. Computing expansion rate deviation during BBN...", "PROCESS")
    deviation = compute_bbn_deviation()
    results['expansion_deviation'] = deviation

    print_status(f"   Redshift range: z = {deviation['z_range'][0]:.2e} to {deviation['z_range'][1]:.2e}", "INFO")
    print_status(f"   Max |ΔH/H|: {deviation['max_deviation']:.2e}", "INFO")
    print_status(f"   Mean |ΔH/H|: {deviation['mean_deviation']:.2e}", "INFO")
    print_status(f"   RMS ΔH/H: {deviation['rms_deviation']:.2e}", "INFO")

    # Compute He-4 yield shift
    print_status("2. Computing He-4 yield shift...", "PROCESS")
    helium = compute_helium_yield_shift(deviation['mean_deviation'])
    results['helium_4'] = helium

    print_status(f"   Y_p (standard): {helium['Y_p_standard']:.4f}", "INFO")
    print_status(f"   Y_p (TEP): {helium['Y_p_tep']:.6f}", "INFO")
    print_status(f"   Fractional shift: {helium['fractional_shift']*100:.4f}%", "INFO")

    # Compute D/H shift
    print_status("3. Computing D/H shift...", "PROCESS")
    deuterium = compute_deuterium_shift(deviation['mean_deviation'])
    results['deuterium'] = deuterium

    print_status(f"   D/H (standard): {deuterium['DH_standard']:.2e}", "INFO")
    print_status(f"   D/H (TEP): {deuterium['DH_tep']:.2e}", "INFO")
    print_status(f"   Fractional shift: {deuterium['fractional_shift']*100:.4f}%", "INFO")

    # Summary
    max_yield_shift = max(
        abs(helium['fractional_shift']),
        abs(deuterium['fractional_shift'])
    )

    results['summary'] = {
        'max_yield_shift_percent': float(max_yield_shift * 100),
        'within_1_percent': max_yield_shift < 0.01,
        'mechanism': 'Scalar field frozen during radiation domination (T^μ_μ = 0)',
        'conclusion': 'TEP preserves BBN yields within 1%' if max_yield_shift < 0.01 else 'BBN constraint violated'
    }

    print_status("")
    print_status(f"Maximum yield shift: {max_yield_shift*100:.4f}%", "INFO")
    print_status(f"Within 1% threshold: {'YES' if max_yield_shift < 0.01 else 'NO'}", "SUCCESS" if max_yield_shift < 0.01 else "ERROR")
    print_status("")
    print_status("Physical mechanism:", "INFO")
    print_status("   During radiation domination, the trace of the stress-energy tensor", "INFO")
    print_status("   vanishes (T^μ_μ = 0 for relativistic matter). This freezes the scalar", "INFO")
    print_status("   field, preventing TEP modifications to the expansion rate during BBN.", "INFO")
    print_status("   The coupling only becomes active when matter dominates (z < 3400).", "INFO")

    # Save results
    output_dir = Path(__file__).parent.parent.parent / 'results' / 'outputs'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / 'step_071_bbn_analysis.json'

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=safe_json_default)

    print_status(f"Results saved to: {output_file.name}", "SUCCESS")

    return results

if __name__ == '__main__':
    main()
