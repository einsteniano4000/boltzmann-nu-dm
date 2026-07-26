"""
Verifica del kernel angolare ridotto (roadmap punto 4, Hohenegger
arXiv:0806.3098) contro l'integrazione numerica 2D esatta della stessa
referenza (eq. 72 del paper: D(k,p,q,r) = (qr/pi) int_A |M|^2/sqrt(F) dcosθq
dcosθr), usata come oracolo indipendente dalla trascrizione delle formule
chiuse D^{n,m} dell'Appendice C (che sono invece verificate in isolamento
in questo stesso file per n+m<=2).

Nota: durante lo sviluppo, un confronto contro questo stesso oracolo ha
stanato due errori di trascrizione dell'Appendice C (esponente k^{n+m+1}
dimenticato, fattore k mancante in un f_i di D^{1,1}) prima che finissero
nel codice di produzione -- da qui l'importanza di tenere questo test.

reduced_kernel tronca l'espansione (eq. 22) a n+m<=2: la tolleranza usata
qui (15%) riflette l'errore di troncamento atteso per l'ampiezza specifica
di questo modulo (propagatore di Majorana con polo entro il range
cinematico accessibile), non un limite di precisione del confronto in se'.
"""
import numpy as np
from scipy import integrate

import collision_prototype as cp


def _D_exact_oracle(k, p, q, r, matrix_elem):
    """eq. 72: D(k,p,q,r) = (qr/pi) * int_A matrix_elem(cosθq,cosθr)/sqrt(F) dcosθq dcosθr."""
    def F(cq, cr):
        sq = np.sqrt(max(0.0, 1.0 - cq**2))
        sr = np.sqrt(max(0.0, 1.0 - cr**2))
        term = (k - q * cq - r * cr)**2 + (q * sq)**2 + (r * sr)**2 - p**2
        return (2.0 * q * r * sq * sr)**2 - term**2

    def integrand(cr, cq):
        Fv = F(cq, cr)
        if Fv <= 0.0:
            return 0.0
        return matrix_elem(cq, cr) / np.sqrt(Fv)

    val, _ = integrate.dblquad(integrand, -1, 1, -1, 1, epsabs=1e-11, epsrel=1e-9)
    return (q * r / np.pi) * val


def test_D00_matches_appendix_C():
    rng = np.random.default_rng(0)
    for _ in range(5):
        k, p, q, r = rng.uniform(0.5, 10, 4)
        exact = _D_exact_oracle(k, p, q, r, lambda cq, cr: 1.0)
        appC = cp._D00(k, p, q, r)
        assert abs(exact - appC) < 5e-3


def test_D01_D02_D11_match_appendix_C():
    rng = np.random.default_rng(3)
    for _ in range(4):
        k, p, q, r = rng.uniform(1, 8, 4)
        for exponent, fn in [
            ((0, 1), cp._D01),
            ((0, 2), cp._D02),
            ((1, 1), cp._D11),
        ]:
            n, m = exponent
            exact = _D_exact_oracle(k, p, q, r, lambda cq, cr, n=n, m=m: cq**n * cr**m)
            appC = fn(k, p, q, r)
            # tolleranza combinata: vicino al bordo singolare del dominio di
            # integrazione (eq. 72) dblquad perde precisione assoluta anche
            # se |exact| e' piccolo, gonfiando l'errore puramente relativo.
            assert abs(appC - exact) < 1e-2 or abs(appC / exact - 1.0) < 0.1


def test_reduced_kernel_matches_exact_amplitude_for_phi_process():
    """Processo phi(k)+phi(p)->nu(q)+nu(r): k,p massivi (mx), q,r massless."""
    mx = cp.m_phi
    rng = np.random.default_rng(11)
    checked = 0
    for _ in range(6):
        k, q, r = rng.uniform(1, 15, 3)
        Ek = np.sqrt(k**2 + mx**2)
        Ep_needed = q + r - Ek
        if Ep_needed < mx:
            continue
        p = np.sqrt(Ep_needed**2 - mx**2)

        def matrix_elem(cq, cr, k=k, q=q, r=r, Ek=Ek):
            Eq, Er = q, r
            t = mx**2 + 0.0 - 2.0 * Ek * Eq + 2.0 * k * q * cq
            u = mx**2 + 0.0 - 2.0 * Ek * Er + 2.0 * k * r * cr
            s = 2.0 * mx**2 - t - u
            return cp.amplitude_sq(s, t, u)

        exact = _D_exact_oracle(k, p, q, r, matrix_elem)
        reduced = cp.reduced_kernel(k, p, q, r, Ek, q, r, mx, 0.0)
        if abs(exact) > 1e-9:
            assert abs(reduced / exact - 1.0) < 0.15
            checked += 1
    assert checked >= 3
