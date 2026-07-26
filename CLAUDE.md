# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Cosa fa questo progetto

Riscrittura in Python (dal Fortran 77 originale) del codice numerico della
tesi di laurea di Antonio Romano (2009, Univ. Napoli Federico II) che
risolve le equazioni di Boltzmann integro-differenziali accoppiate
all'equazione di Friedmann per l'evoluzione fuori equilibrio della
distribuzione dei neutrini in presenza di un'interazione neutrino-WIMP
(materia oscura), come input per calcoli di nucleosintesi primordiale (BBN).

Leggere **`README.md`** prima di modificare la fisica: contiene il modello
(Lagrangiana, processi, equazioni della tesi con numerazione) e lo stato
dettagliato di ogni parte del codice. I tre PDF in `docs/` sono le fonti
primarie per le formule esatte (tesi originale, Hohenegger per il kernel
angolare, Dolgov-Hansen-Semikoz per le distorsioni spettrali) — consultarli
prima di toccare `reduced_kernel`/`amplitude_sq`/`dzdx`.

## Setup e comandi

Non c'è un venv committato. Prima di eseguire qualunque cosa:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Test (9 test, ~2-3 minuti — i più lenti fanno `dblquad` per validare il
kernel di Hohenegger contro un oracolo esatto):

```bash
.venv/bin/pytest tests/ -q
.venv/bin/pytest tests/test_jacobian.py -q          # un solo file
.venv/bin/pytest tests/test_jacobian.py::test_name -q  # un solo test
```

Sanity check minimo (integra x: 1→3 e stampa lo stato):

```bash
.venv/bin/python src/collision_prototype.py
```

Script "scientifici" (producono i grafici in `plots/`, usano
`collision_prototype` come libreria via `sys.path` in testa a ciascuno):

```bash
.venv/bin/python scripts/plot_distortion.py   # -> plots/neutrino_distortion.png
.venv/bin/python scripts/plot_freezeout.py     # -> plots/neutrino_freezeout.png
```

Non esiste build/lint configurato in questo repo (nessun pyproject.toml,
setup.cfg, ruff/flake8/tox).

## Architettura

Tutto il codice fisico vive in un unico modulo, **`src/collision_prototype.py`**
(la struttura a moduli separati abbozzata nel README — `grid.py`, `kernel.py`,
`friedmann.py`, `solver.py` — non è ancora stata realizzata):

- **Stato dell'ODE**: vettore concatenato `[f_phi(y_1..y_M), f_nu(y_1..y_M), z]`
  su una griglia fissa di momenti comoventi `y` (M punti, M=40 di default —
  tenerlo basso finché si valida; la tesi originale usava M=200).
- **RHS** (`rhs(x, state)`): calcola `df_phi/dx`, `df_nu/dx` (integrali di
  collisione) e `dz/dx` (Friedmann, `dzdx`), poi li concatena.
- **Ogni funzione fisica esiste in coppia naive/vettorizzata**:
  `_collision_phi_naive`/`_collision_nu_naive` (doppio loop Python esplicito
  su q,r, O(M³)) sono la ground truth usata solo in
  `tests/test_kernel_vs_naive.py`; `collision_phi`/`collision_nu`
  (broadcasting su meshgrid, quelle usate dal solver) devono restare
  fisicamente identiche — qualunque modifica alla fisica va fatta in
  **entrambe** le versioni, poi verificata dal test di regressione.
- **Jacobiano analitico** (`rhs_jac`): passato a `solve_ivp(..., jac=rhs_jac)`
  al posto della stima per differenze finite di scipy (che a M=200 dominava
  il costo, ~95% delle valutazioni RHS). `jac_collision_phi`/`jac_collision_nu`
  calcolano i blocchi densi A,B,C,D per broadcasting; il contributo
  dell'interpolazione lineare (per dedurre l'impulso mancante dalla
  conservazione dell'energia) è sparso e accumulato con `np.add.at`
  (scatter-add) — replica esattamente la convenzione di
  `interp1d(bounds_error=False, fill_value=0.0)`. Solo il blocco d/dz è a
  differenza finita (economico: agisce solo su `dzdx`, non sui costosi
  integrali collisionali). Validato in `tests/test_jacobian.py` contro una
  Jacobiana a differenze finite dirette (non quella interna di scipy —
  `sol.nfev`/`njev` non contano il probing interno di `num_jac`, vedi
  `benchmarks/timing_notes.md`).
- **Kernel angolare ridotto** (`reduced_kernel`, `_D00`/`_D01`/`_D02`/`_D11`):
  implementa la riduzione di Hohenegger (arXiv:0806.3098) dell'integrale
  angolare in forma chiusa, troncata a n+m≤2 nell'espansione in
  cos(θ)ⁿcos(θ)ᵐ. I coefficienti di Taylor dell'ampiezza specifica di questo
  modulo (`amplitude_sq`, eq. 3.84 della tesi) sono presi per differenze
  finite centrate attorno a cos(θ)=0, non derivati a mano. Le formule
  chiuse D^{n,m} sono validate contro l'integrazione numerica 2D esatta
  (oracolo indipendente) in `tests/test_hohenegger_kernel.py` — questo
  confronto ha già stanato due errori di trascrizione nell'Appendice C del
  paper originale, quindi **non rimuovere/indebolire quel test** se si
  ritocca una formula D^{n,m}.
- **Friedmann** (`dzdx`, `F1_F2`): le funzioni F1, F2 (eq. 3.102-3.104) sono
  riscritte come `expit(u)*(1-expit(u))` (pdf logistica) invece di
  `exp`/`cosh` diretti, per stabilità numerica a grandi argomenti — non
  semplificare questa riscrittura.

## Convenzioni specifiche del dominio

- Unità naturali, scala di riferimento `m_ref = m_phi`. Parametri fisici
  (`g`, `m_phi`, `m_N`) sono costanti modulo in testa a
  `collision_prototype.py`, non parametri a riga di comando.
- `g` fisico (1e-3, eq. 3.76 della tesi) produce distorsioni troppo piccole
  da vedere direttamente in un'integrazione breve. `scripts/plot_distortion.py`
  usa un `g` più grande solo per demo qualitativa; `scripts/plot_freezeout.py`
  fa la cosa corretta — integra con un `g` "sicuro" e riscala il risultato
  sfruttando che |M̄|² ∝ g² (linearità verificata numericamente). Quando si
  aggiungono nuovi script che devono mostrare l'effetto fisico reale, seguire
  lo schema di `plot_freezeout.py`, non quello di `plot_distortion.py`.
- Distorsione spettrale: usare sempre la deviazione **assoluta**
  `f - f_eq` come metrica primaria, mai quella relativa `(f-f_eq)/f_eq` su
  tutto il range di `y` — `f_nu_eq(y)` decade esponenzialmente, quindi la
  metrica relativa diverge vicino al bordo della griglia per un artefatto
  della metrica (denominatore quasi-zero), non un problema fisico o
  numerico. Vedi commento in testa a `scripts/plot_freezeout.py`.
- Il neutrino è trattato come **specie unica generica** (ν_L), senza indice
  di sapore — coerente con la Lagrangiana della tesi (eq. 3.76), che non
  distingue ν_e/ν_μ/ν_τ.
- Il fattore H (espansione dell'universo) è omesso in entrambe le equazioni
  cinetiche di collisione — approssimazione preesistente e voluta, non un
  bug da correggere silenziosamente.
