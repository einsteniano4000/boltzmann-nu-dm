"""
Esegue l'integrazione completa (eqs. 3.94, 3.95, 3.102) e produce tre grafici:

1. Curva di freeze-out: la distorsione ASSOLUTA massima |f_nu - f_nu_eq| in
   funzione di x, che satura invece di crescere indefinitamente -- perche'
   con m_ref=m_phi la massa del WIMP in unita' di codice e' mx=x, quindi
   verso x~20-30 il phi diventa fortemente non relativistico/soppresso alla
   Boltzmann e il canale di annichilazione si spegne (freeze-out termico
   standard).

2. Forma spettrale ASSOLUTA (f_nu - f_nu_eq), (f_phi - f_phi_eq) vs y dopo
   il freeze-out: ben educata su tutto il range, picco a y moderato (dove
   la distribuzione termica ha peso), decade sia per y piccolo che grande.

3. Forma spettrale RELATIVA delta = (f-f_eq)/f_eq, ma ristretta a y<10 dove
   f_nu_eq non e' trascurabile.

Nota importante (scoperta durante lo sviluppo): un primo tentativo di
graficare la distorsione RELATIVA delta_nu = (f_nu-f_nu_eq)/f_nu_eq su
tutto il range y (fino a y_max=20, poi testato fino a y_max=40) mostrava
una risalita ripidissima verso il bordo della griglia (fino a delta~3e4 a
y=39.5!). Sembrava un artefatto del cutoff finito, ma verificando la
deviazione ASSOLUTA (f_nu-f_nu_eq) allo stesso punto si vede che resta
piccola e ben educata (~2e-13), monotonamente decrescente con y. La vera
causa: f_nu_eq(y) = 1/(e^y+1) decade esponenzialmente (f_eq(20)~2e-9,
f_eq(40)~4e-18), quindi qualunque deviazione assoluta minuscola, divisa per
un denominatore quasi-zero, produce un rapporto enorme senza che ci sia
nulla di fisicamente o numericamente anomalo -- e' un artefatto della
METRICA (distorsione relativa), non del codice. Da qui l'uso della
distorsione assoluta come metrica primaria in questo script, con quella
relativa relegata a un pannello e ristretta al range dove ha senso.

Nota sulla tecnica di rescaling: a g=1e-3 (valore fisico, tesi eq. 3.76) la
deviazione e' cosi' piccola che integrarla direttamente rischia di
confondersi con il rumore numerico del solver. Si sfrutta che |M_bar|^2 ~
g^2 (eq. 3.84): nel regime di piccola perturbazione la deviazione risponde
linearmente al tasso di collisione, quindi scala come g^2 (verificato
numericamente: g=0.05->0.2->0.5 riproducono un fattore 16 e 6.25 esatti).
Si integra con un g "sicuro" (0.05) e si riscala a g=1e-3 col fattore
(1e-3/0.05)^2.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

import collision_prototype as cp

G_SAFE = 0.05       # regime lineare, sopra il rumore numerico del solver
G_PHYSICAL = 1e-3   # valore di benchmark della tesi (eq. 3.76)
RESCALE = (G_PHYSICAL / G_SAFE) ** 2

X_FREEZE_SCAN = [3, 5, 8, 10, 15, 20, 25, 30, 40]
X_FINAL = 40.0
Y_REL_MAX = 10.0    # range dove f_nu_eq non e' trascurabile (f_eq(10)~5.8e-5)

cp.g = G_SAFE
M = cp.M
y = cp.y
f_nu_eq = cp.f_nu0
f_phi_eq = cp.f_phi0

max_absdev_vs_x = []
for x_end in X_FREEZE_SCAN:
    sol = solve_ivp(cp.rhs, (1.0, x_end), cp.state0, method="BDF", jac=cp.rhs_jac,
                     rtol=1e-8, atol=1e-12, dense_output=False)
    f_nu = sol.y[M:2 * M, -1]
    abs_dev = f_nu - f_nu_eq
    max_absdev_vs_x.append(np.max(np.abs(abs_dev)))
    print(f"x_end={x_end:4.0f}: status={sol.status} nfev={sol.nfev:4d}  "
          f"max|f_nu-f_nu_eq|(g={G_SAFE})={max_absdev_vs_x[-1]:.3e}  "
          f"-> scaled to g={G_PHYSICAL}: {max_absdev_vs_x[-1]*RESCALE:.3e}")

max_absdev_vs_x = np.array(max_absdev_vs_x)
max_absdev_scaled = max_absdev_vs_x * RESCALE

sol_final = solve_ivp(cp.rhs, (1.0, X_FINAL), cp.state0, method="BDF", jac=cp.rhs_jac,
                       rtol=1e-8, atol=1e-12, dense_output=False)
f_phi_final = sol_final.y[0:M, -1]
f_nu_final = sol_final.y[M:2 * M, -1]

absdev_nu_scaled = (f_nu_final - f_nu_eq) * RESCALE
absdev_phi_scaled = (f_phi_final - f_phi_eq) * RESCALE

rel_mask = y <= Y_REL_MAX
delta_nu_scaled = (f_nu_final - f_nu_eq) / f_nu_eq * RESCALE
delta_phi_scaled = (f_phi_final - f_phi_eq) / f_phi_eq * RESCALE

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))

ax1.plot(X_FREEZE_SCAN, max_absdev_scaled, "o-", color="C0")
ax1.set_xlabel("x (tempo comovente adimensionale)")
ax1.set_ylabel(r"max$_y$ $|f_\nu - f_\nu^{eq}|$  (riscalato a $g=$" + f"{G_PHYSICAL})")
ax1.set_yscale("log")
ax1.set_title("Freeze-out: la distorsione assoluta satura")
ax1.grid(alpha=0.3, which="both")
ax1.axvline(cp.m_phi, color="gray", ls="--", lw=1,
            label=r"$x=m_\phi$ (WIMP diventa non relativistico, $m_x=x$)")
ax1.legend(fontsize=8)

ax2.axhline(0.0, color="gray", lw=0.8)
ax2b = ax2.twinx()
line_phi, = ax2.plot(y, absdev_phi_scaled, "C1-", label=r"$f_\phi - f_\phi^{eq}$ (asse sx)")
line_nu, = ax2b.plot(y, absdev_nu_scaled, "C0-", label=r"$f_\nu - f_\nu^{eq}$ (asse dx)")
ax2.set_xlabel("y (momento comovente)")
ax2.set_ylabel(r"$f_\phi - f_\phi^{eq}$ (a $g=$" + f"{G_PHYSICAL})", color="C1")
ax2b.set_ylabel(r"$f_\nu - f_\nu^{eq}$ (a $g=$" + f"{G_PHYSICAL})", color="C0")
ax2.set_title(f"Forma spettrale ASSOLUTA dopo il freeze-out (x={X_FINAL:.0f})")
ax2.legend(handles=[line_phi, line_nu], fontsize=8)
ax2.grid(alpha=0.3)
ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
ax2b.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

ax3.axhline(0.0, color="gray", lw=0.8)
ax3.plot(y[rel_mask], delta_nu_scaled[rel_mask], "C0-", label=r"$\delta_\nu$")
ax3.plot(y[rel_mask], delta_phi_scaled[rel_mask], "C1-", label=r"$\delta_\phi$")
ax3.set_xlabel("y (momento comovente)")
ax3.set_ylabel(r"distorsione relativa $\delta$ (a $g=$" + f"{G_PHYSICAL})")
ax3.set_title(f"Forma spettrale RELATIVA (solo y<{Y_REL_MAX:.0f}, dove $f_\\nu^{{eq}}$ non e' trascurabile)")
ax3.legend(fontsize=8)
ax3.grid(alpha=0.3)
ax3.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

fig.suptitle(f"g fisico = {G_PHYSICAL} (tesi eq. 3.76) -- ottenuto per rescaling g^2 da g={G_SAFE}")
fig.tight_layout()

out_path = os.path.join(os.path.dirname(__file__), "..", "plots", "neutrino_freezeout.png")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
fig.savefig(out_path, dpi=150)
print("Grafico salvato in:", os.path.abspath(out_path))
