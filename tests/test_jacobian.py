"""
Verifica della Jacobiana analitica vettorizzata (roadmap punto 3, rhs_jac)
contro una Jacobiana a differenze finite calcolata direttamente su rhs()
(differenze centrate componente per componente, non quella interna di scipy
-- vedi benchmarks/timing_notes.md per il perche' non ci si puo' fidare di
sol.nfev/njev per questo confronto).

amp2 (eq. 3.84) non dipende da f, quindi i blocchi A,B,C,D (accoppiamento
fra le due specie) sono esatti in linea di principio; il confronto qui
serve a stanare errori di derivazione/implementazione, non approssimazioni
attese. Il blocco d/dz (G, ed E,F che lo attraversano) e' invece ottenuto da
una differenza finita su dzdx(): li' ci si aspetta un piccolo residuo dovuto
al rumore numerico di scipy.integrate.quad (F1,F2), non un errore.
"""
import numpy as np

import collision_prototype as cp


def _perturbed_state(seed, z, scale=0.1):
    rng = np.random.default_rng(seed)
    state = cp.state0.copy()
    state[:cp.M] *= (1.0 + scale * rng.standard_normal(cp.M))
    state[cp.M:2 * cp.M] *= (1.0 + scale * rng.standard_normal(cp.M))
    state[2 * cp.M] = z
    return state


def _fd_jacobian(x, state, h=1e-6):
    n = len(state)
    J_fd = np.zeros((n, n))
    for j in range(n):
        hj = h * max(abs(state[j]), 1.0)
        sp = state.copy(); sp[j] += hj
        sm = state.copy(); sm[j] -= hj
        J_fd[:, j] = (cp.rhs(x, sp) - cp.rhs(x, sm)) / (2.0 * hj)
    return J_fd


def _check(x, state, rtol=1e-6, atol=1e-9):
    J_analytic = cp.rhs_jac(x, state)
    J_fd = _fd_jacobian(x, state)

    diff = np.abs(J_analytic - J_fd)
    mask = np.abs(J_fd) > 1e-8
    rel = diff[mask] / np.abs(J_fd[mask])

    assert diff.max() < atol or rel.max() < rtol, (
        f"max abs diff={diff.max():.3e}, max rel diff={rel.max():.3e}"
    )


def test_jacobian_matches_finite_difference_at_equilibrium():
    _check(1.0, cp.state0.copy())


def test_jacobian_matches_finite_difference_perturbed_state():
    _check(1.7, _perturbed_state(seed=1, z=1.3, scale=0.05))
    _check(2.9, _perturbed_state(seed=7, z=2.1, scale=0.2))
    _check(1.05, _perturbed_state(seed=42, z=1.0, scale=0.2))


def test_jacobian_dense_blocks_are_tight():
    """I blocchi A,B,C,D (accoppiamento phi<->nu) non dipendono dal rumore
    numerico di quad: qui la tolleranza puo' essere stretta."""
    state = _perturbed_state(seed=1, z=1.3, scale=0.05)
    x = 1.7
    M = cp.M

    J_analytic = cp.rhs_jac(x, state)
    J_fd = _fd_jacobian(x, state)

    dense = np.s_[0:2 * M, 0:2 * M]
    diff = np.abs(J_analytic[dense] - J_fd[dense])
    mask = np.abs(J_fd[dense]) > 1e-8
    rel = diff[mask] / np.abs(J_fd[dense][mask])

    assert rel.max() < 1e-6
