"""
Esegue l'integrazione completa (eqs. 3.94, 3.95, 3.102) e grafica la
distorsione spettrale dei neutrini rispetto all'equilibrio, nello stile
delle Fig. 4-5 di Dolgov, Hansen, Semikoz (1997), docs/dolgov_hansen_semikoz_1997.pdf:

    delta(y) = (f_nu(y, x_finale) - f_nu_eq(y)) / f_nu_eq(y)

Nota sul coupling: il valore fisico di benchmark g=1e-3 (tesi, eq. 3.76)
produce una distorsione troppo piccola per essere visibile su un intervallo
x di integrazione ragionevole (~1e-11 relativo su x:1->3). Qui g e'
aumentato a 0.5 solo per rendere l'effetto visibile nel grafico -- non e'
il valore fisico del modello, e' scelto per dimostrazione rapida. Con
g=0.5 e x:1->15 la deviazione massima resta ~2%, f_nu rimane fisico
(in [0,1]).

Per l'analisi al valore fisico g=1e-3 (via rescaling g^2 e curva di
freeze-out) vedi scripts/plot_freezeout.py.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

import collision_prototype as cp

G_DEMO = 0.5
X_SPAN = (1.0, 15.0)

cp.g = G_DEMO

sol = solve_ivp(cp.rhs, X_SPAN, cp.state0, method="BDF", jac=cp.rhs_jac,
                 rtol=1e-6, atol=1e-10, dense_output=False)

print("Stato integrazione:", sol.status, "-", sol.message)
print("Numero di valutazioni RHS:", sol.nfev)

M = cp.M
y = cp.y
f_phi_final = sol.y[0:M, -1]
f_nu_final = sol.y[M:2 * M, -1]
z_final = sol.y[2 * M, -1]

f_nu_eq = cp.f_nu0
f_phi_eq = cp.f_phi0

delta_nu = (f_nu_final - f_nu_eq) / f_nu_eq
delta_phi = (f_phi_final - f_phi_eq) / f_phi_eq

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 8), sharex=True)

ax1.plot(y, f_nu_final, "C0-", lw=2.5, zorder=1, label=rf"$f_\nu$ finale ($x={X_SPAN[1]}$)")
ax1.plot(y, f_phi_final, "C1-", lw=2.5, zorder=1, label=rf"$f_\phi$ finale ($x={X_SPAN[1]}$)")
# curve di equilibrio disegnate SOPRA (zorder maggiore), tratteggio piu' spesso:
# con una distorsione piccola (~2%) altrimenti finiscono quasi del tutto coperte
# dalle curve finali sottostanti (stesso ordine di grandezza, disegnate prima).
ax1.plot(y, f_nu_eq, "k--", lw=1.5, zorder=2, label=r"$f_\nu$ equilibrio (Fermi-Dirac, $x=1$)")
ax1.plot(y, f_phi_eq, "k:", lw=1.5, zorder=2, label=r"$f_\phi$ equilibrio (Bose-Einstein, $x=1$)")
ax1.set_ylabel("f(y)")
ax1.set_title(f"Evoluzione delle distribuzioni (g={G_DEMO}, x: {X_SPAN[0]}->{X_SPAN[1]}, M={M})")
ax1.legend(fontsize=8)
ax1.grid(alpha=0.3)

ax2.axhline(0.0, color="gray", lw=0.8)
ax2.plot(y, delta_nu, "C0-", label=r"$\delta_\nu = (f_\nu - f_\nu^{eq})/f_\nu^{eq}$")
ax2.plot(y, delta_phi, "C1-", label=r"$\delta_\phi = (f_\phi - f_\phi^{eq})/f_\phi^{eq}$")
ax2.set_xlabel("y (momento comovente)")
ax2.set_ylabel(r"distorsione relativa $\delta$")
ax2.set_title("Distorsione spettrale (stile Dolgov-Hansen-Semikoz 1997, Fig. 5)")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3)

fig.tight_layout()

out_path = os.path.join(os.path.dirname(__file__), "..", "plots", "neutrino_distortion.png")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
fig.savefig(out_path, dpi=150)
print("Grafico salvato in:", os.path.abspath(out_path))
