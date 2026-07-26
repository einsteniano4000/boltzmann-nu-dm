"""
Confronto kernel vettorizzato vs naive (roadmap punto 2).

collision_phi/collision_nu (usate dal solver) sono la versione vettorizzata
su meshgrid (q,r) di _collision_phi_naive/_collision_nu_naive (doppio loop
Python O(M^3), tenute solo come ground truth di riferimento). Devono
produrre lo stesso risultato entro la precisione floating-point: stessa
fisica, solo un'implementazione diversa.
"""
import numpy as np
from scipy.interpolate import interp1d

import collision_prototype as cp


def _interp(y, f):
    return interp1d(y, f, bounds_error=False, fill_value=0.0)


def _perturbed_state(seed):
    rng = np.random.default_rng(seed)
    f_phi = cp.f_phi0 * (1.0 + 0.1 * rng.standard_normal(cp.M))
    f_nu = cp.f_nu0 * (1.0 + 0.1 * rng.standard_normal(cp.M))
    return f_phi, f_nu


def test_collision_phi_vectorized_matches_naive():
    for x in (1.0, 1.5, 2.7):
        for f_phi, f_nu in (( cp.f_phi0, cp.f_nu0), _perturbed_state(1), _perturbed_state(2)):
            interp_phi = _interp(cp.y, f_phi)
            naive = cp._collision_phi_naive(f_phi, f_nu, x, interp_phi)
            vectorized = cp.collision_phi(f_phi, f_nu, x, interp_phi)
            assert np.allclose(naive, vectorized, rtol=1e-10, atol=1e-15)


def test_collision_nu_vectorized_matches_naive():
    for x in (1.0, 1.5, 2.7):
        for f_phi, f_nu in (( cp.f_phi0, cp.f_nu0), _perturbed_state(1), _perturbed_state(2)):
            interp_nu = _interp(cp.y, f_nu)
            naive = cp._collision_nu_naive(f_phi, f_nu, x, interp_nu)
            vectorized = cp.collision_nu(f_phi, f_nu, x, interp_nu)
            assert np.allclose(naive, vectorized, rtol=1e-10, atol=1e-15)
