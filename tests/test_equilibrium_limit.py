"""
Verifica del limite di equilibrio richiesto dal README (roadmap punto 1):
se l'interazione nu-DM e' spenta (g -> 0), i due integrali collisionali
(eq. 3.94 per f_phi, eq. 3.95 per f_nu) devono annullarsi identicamente,
qualunque sia lo stato f_phi, f_nu -- l'ampiezza |M_bar|^2 (eq. 3.84) e'
proporzionale a g^2, quindi con g=0 non c'e' alcun termine di collisione
che possa spingere f fuori dall'equilibrio.
"""
import numpy as np
from scipy.interpolate import interp1d

import collision_prototype as cp


def test_dfdx_zero_when_coupling_off(monkeypatch):
    monkeypatch.setattr(cp, "g", 0.0)

    interp_phi = interp1d(cp.y, cp.f_phi0, bounds_error=False, fill_value=0.0)
    interp_nu = interp1d(cp.y, cp.f_nu0, bounds_error=False, fill_value=0.0)

    dfphi_dx = cp.collision_phi(cp.f_phi0, cp.f_nu0, 1.0, interp_phi)
    dfnu_dx = cp.collision_nu(cp.f_phi0, cp.f_nu0, 1.0, interp_nu)

    assert np.allclose(dfphi_dx, 0.0)
    assert np.allclose(dfnu_dx, 0.0)
