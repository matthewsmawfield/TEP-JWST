#!/usr/bin/env python3
"""Compare four depth and redshift kernels with the same mass correction."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.logger import TEPLogger, set_step_logger, print_status
from scripts.utils.tep_model import (
    KAPPA_GAL, PHI_REF_0, RESPONSE_KERNEL_N_REF,
    get_potential_depth_from_log_mh, high_redshift_sps_exponent,
    stellar_to_halo_mass_behroozi_like,
)

OBSERVABLES = {
    'dust': (1, 1.0), 'age_ratio': (1, 1.0), 'met': (1, 0.5),
    'log_ssfr': (-1, 0.5), 'color': (1, 0.5),
}


def solve_variant(observed_mass, z, depth_factor, redshift_factor):
    """Solve the same bounded mass equation for each kernel by bisection."""
    n_sps = high_redshift_sps_exponent(z)
    coeff = KAPPA_GAL / (2.5 * RESPONSE_KERNEL_N_REF) * redshift_factor

    def log_response(mass):
        halo = stellar_to_halo_mass_behroozi_like(mass, z)
        depth = get_potential_depth_from_log_mh(halo) * depth_factor
        return np.clip(coeff * (depth - PHI_REF_0), -2, 2)

    # Clipping bounds the possible true mass to this interval. The
    # mass equation increases monotonically with true mass on this map.
    low = observed_mass - 2 * n_sps
    high = observed_mass + 2 * n_sps
    for _ in range(36):
        center = (low + high) / 2
        above = center + n_sps * log_response(center) > observed_mass
        high = np.where(above, center, high)
        low = np.where(above, low, center)
    return log_response((low + high) / 2)


def signed_score(x, observables):
    total = 0.0
    for values, sign, weight in observables:
        rho = pearsonr(x, values).statistic
        if np.isfinite(rho) and sign * rho > 0:
            total += weight * rho**2
    return float(total)


def main():
    name = 'step_181_kernel_variant_test'
    set_step_logger(TEPLogger(name, log_file_path=PROJECT_ROOT / 'logs' / f'{name}.log'))
    source = PROJECT_ROOT / 'results/interim/step_002_uncover_full_sample_tep.csv'
    df = pd.read_csv(source)
    df = df.loc[df['z_phot'] > 6]
    used = {k: spec for k, spec in OBSERVABLES.items() if k in df and df[k].notna().sum() > 50}
    df = df.dropna(subset=['log_Mstar', *used])
    m, z = (df[c].to_numpy() for c in ('log_Mstar', 'z_phot'))
    obs = [(df[k].to_numpy(), *spec) for k, spec in used.items()]
    explicit_z = np.sqrt(1 + z)
    evolving_depth = (0.3 * (1 + z)**3 + 0.7)**(1 / 3)
    factors = {
        'canonical': (1, explicit_z),
        'virial_plus_sqrt': (evolving_depth, explicit_z),
        'virial_only': (evolving_depth, 1),
        'frozen_only': (1, 1),
    }
    variants = {}
    for key, (depth, epoch) in factors.items():
        log_response = solve_variant(m, z, depth, epoch)
        response = 10**log_response
        variants[key] = {
            'score': signed_score(log_response, obs),
            'score_exponential_RML_at_canonical_kappa': signed_score(response, obs),
            'max_RML_at_canonical_kappa': float(response.max()),
            'n_at_response_bounds': int(np.sum(np.abs(log_response) == 2)),
        }
        print_status(f"{key}: score(log R)={variants[key]['score']:.4f}, "
                     f"score(R)={variants[key]['score_exponential_RML_at_canonical_kappa']:.4f}")
    best_log = max(variants, key=lambda key: variants[key]['score'])
    best_response = max(variants, key=lambda key: variants[key]['score_exponential_RML_at_canonical_kappa'])
    result = {
        'step': '181', 'name': 'kernel_variant_test', 'data': source.name, 'n': len(df),
        'observables': {k: {'sign': v[0], 'weight': v[1]} for k, v in used.items()},
        'verdict': {
            'canonical_score': variants['canonical']['score'], 'canonical_kappa': KAPPA_GAL,
            'variants': variants, 'best_log_score': best_log, 'best_response_score': best_response,
            'interpretation': (
                'All variants use the same self-consistent halo mapping, response bounds, '
                'and fixed benchmark. These in-sample SED scores are descriptive. '
                'The preferred variant depends on scoring the response or its logarithm.'
            ),
        },
    }
    target = PROJECT_ROOT / 'results/outputs' / f'{name}.json'
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print_status(f'Wrote {target}', 'SUCCESS')


if __name__ == '__main__':
    main()
