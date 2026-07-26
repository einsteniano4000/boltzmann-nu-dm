# Boltzmann ν–DM: distribuzione dei neutrini in presenza di interazioni con materia oscura

## Contesto

Questo progetto riprende e riscrive il codice numerico sviluppato nella tesi
di laurea:

> Antonio Romano, *"Influenza delle interazioni tra neutrini e materia oscura
> sulla nucleosintesi primordiale"*, Univ. Napoli Federico II, AA 2008/2009
> (relatori: G. Miele, G. Mangano, O. Pisanti; correlatore: G. Longo).

Il codice originale (Fortran 77) risolveva un sistema di equazioni di
Boltzmann integro-differenziali accoppiate all'equazione di Friedmann, per
determinare la funzione di distribuzione fuori equilibrio dei neutrini in
presenza di un'interazione neutrino–WIMP, come input per il calcolo della
nucleosintesi primordiale (BBN). Il codice originale non fu mai stabilizzato
per problemi di **stiffness** e **lentezza** (l'integrale di collisione
veniva ricalcolato per intero ad ogni valutazione del RHS, invece di essere
ridotto analiticamente).

La tesi trae ispirazione dal modello proposto in:

> C. Boehm, Y. Farzan, T. Hambye, S. Palomares-Ruiz, S. Pascoli, *"Are small
> neutrino masses unveiling the missing mass problem of the Universe?"*
> (2006), arXiv:hep-ph/0612228.

che introduce la stessa Lagrangiana di interazione `L ⊃ g φ N̄ ν_L` (eq. 1
del paper) per legare massa dei neutrini e abbondanza di materia oscura.
Il paper tratta ν_L come specie unica, senza indice di sapore — gli autori
stessi notano che tenere conto degli effetti di sapore (a quale
combinazione di sapori è accoppiato N) avrebbe richiesto un lavoro
successivo, mai pubblicato. Questa è l'origine, non un difetto introdotto
dalla riscrittura, del trattamento a specie unica generica adottato anche
in questo codice (vedi "Modello fisico" più sotto).

Questa riscrittura in Python riproduce lo stesso calcolo fisico risolvendo
i due problemi di performance del codice originale con un approccio più
moderno (vettorizzazione NumPy, Jacobiano analitico, riduzione angolare
in forma chiusa) — vedi "Stato del codice" più sotto.

## Modello fisico

Lagrangiana di interazione (tesi, eq. 3.76):

```
L = g φ (N̄ ν_L + ν̄_L N)
```

- `φ`: WIMP, scalare reale neutro.
- `N`: fermione di Majorana pesante (mediatore).
- `ν_L`: neutrino standard, left-handed, trattato come specie unica generica
  (non distingue ν_e/ν_μ/ν_τ — coerente con la tesi e con il paper
  ispiratore di Boehm et al., hep-ph/0612228, nessuno dei due introduce un
  indice di sapore in questo modello).

Processi rilevanti:
- annichilazione φφ ↔ νν (albero, canali t/u — tesi Fig. 3.3, eq. 3.84);
- massa radiativa di Majorana per ν_L generata a un loop (tesi Fig. 3.2, eq. 3.77) — non serve per l'evoluzione cinetica, ma fissa il legame mν–abbondanza DM (eq. 3.79).

Equazioni risolte (riferimenti agli eq. della tesi):
- Eq. cinetica per f_φ(x,y): 3.94
- Eq. cinetica per f_ν(x,y): 3.95
- Eq. di Friedmann per z(x): 3.102
- Metodo di discretizzazione a griglia (mesh method): 3.105–3.109
- Riduzione del kernel angolare in serie di funzioni di Bessel: 3.114–3.116
  (Hohenegger, arXiv:0806.3098)

## Stato del codice

Il codice fisico è interamente in `src/collision_prototype.py`. È
funzionante e validato (9/9 test in `tests/` passano):

- **equazione di Friedmann** per z(x): implementata con la 3.102 esatta
  (funzioni F1, F2 via `scipy.integrate.quad`, riscritte come
  `expit(u)*(1-expit(u))` per stabilità numerica);
- **bilancio df_ν/dx**: usa `collision_nu` (eq. 3.95 vera, con Fstat e
  fattori cinematici propri, incluso il fattore di spazio delle fasi
  `(yq/Eq)(yr/Er)`);
- **kernel angolare**: `reduced_kernel` implementa la riduzione di
  Hohenegger (arXiv:0806.3098), troncata a n+m≤2 nell'espansione in
  cos(θ_kq)ⁿcos(θ_kr)ᵐ (eq. 22) — vera integrazione angolare (non una
  valutazione collineare a un solo angolo implicito). Le formule chiuse
  D^{n,m} (Appendice C del paper) sono validate contro l'integrale numerico
  esatto di Hohenegger (eq. 72) in `tests/test_hohenegger_kernel.py`;
  durante la trascrizione questo confronto ha stanato due errori
  nell'Appendice C del paper originale (esponente k^{n+m+1} dimenticato,
  fattore k mancante in un f_i di D^{1,1}). Troncamento a n+m≤2 concorda con
  l'oracolo esatto a ~1-3% per l'ampiezza specifica di questo modulo. Ordini
  superiori richiederebbero i simboli di Wigner 3j/6j (eq. 45-47) — non
  implementati (complessità/rischio di trascrizione non giustificato dal
  guadagno di precisione atteso);
- **integrale di collisione**: vettorizzato su meshgrid (q,r) invece del
  doppio loop Python originale; le versioni naive (`_collision_phi_naive`,
  `_collision_nu_naive`) sono tenute solo come ground truth di regressione
  in `tests/test_kernel_vs_naive.py`. Speedup ~100-180x, vedi
  `benchmarks/timing_notes.md`;
- **Jacobiano**: `rhs_jac` (analitico, vettorizzato) passato come `jac=` a
  `solve_ivp` al posto della stima per differenze finite di scipy. Validato
  contro una Jacobiana a differenze finite dirette in
  `tests/test_jacobian.py`. Speedup end-to-end ~17x a M=200 (da ~5 minuti a
  ~18 secondi per l'integrazione x:1→3), vedi `benchmarks/timing_notes.md`;
- il fattore H (espansione dell'universo) è omesso in entrambe le equazioni
  cinetiche — approssimazione voluta, non un difetto noto.

**Non ancora fatto**: la struttura a moduli separati (`grid.py`, `kernel.py`,
`friedmann.py`, `solver.py`) resta un'idea per un refactoring futuro — tutto
il codice fisico vive ancora in un unico file. Valutare la migrazione a un
linguaggio compilato (C/C++/Fortran moderno) solo se necessario dopo aver
verificato che Python vettorizzato + Jacobiano analitico non bastino più.

## Setup e utilizzo

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# test (9 test, ~2-3 minuti)
.venv/bin/pytest tests/ -q

# sanity check minimo: integra x:1->3 e stampa lo stato
.venv/bin/python src/collision_prototype.py

# grafici fisici (salvati in plots/)
.venv/bin/python scripts/plot_distortion.py   # -> plots/neutrino_distortion.png
.venv/bin/python scripts/plot_freezeout.py     # -> plots/neutrino_freezeout.png
```

I parametri fisici (`g`, `m_phi`, `m_N`) e di griglia (`M`, `y_max`) sono
costanti in testa a `src/collision_prototype.py`, non argomenti a riga di
comando. Nota su `g`: il valore fisico (1e-3, eq. 3.76) produce una
distorsione troppo piccola da vedere in un'integrazione breve —
`scripts/plot_freezeout.py` integra con un `g` più grande "sicuro" e
riscala il risultato sfruttando che |M̄|² ∝ g² (vedi commenti nello script).

## Struttura di progetto

```
boltzmann-nu-dm/
├── README.md
├── CLAUDE.md                  <- guida per Claude Code (comandi, architettura)
├── docs/
│   ├── romano_2009_tesi.pdf              <- tesi originale
│   ├── boehm.pdf                          <- paper ispiratore della tesi (arXiv:hep-ph/0612228)
│   ├── dolgov_hansen_semikoz_1997.pdf    <- distorsioni spettrali (arXiv hep-ph/9703315)
│   └── hohenegger_2008.pdf               <- kernel angolare (arXiv:0806.3098)
├── src/
│   └── collision_prototype.py <- tutta la fisica: griglia, kernel, Friedmann, Jacobiano, solver
├── scripts/
│   ├── plot_distortion.py     <- distorsione spettrale (stile Dolgov-Hansen-Semikoz)
│   └── plot_freezeout.py      <- curva di freeze-out a g fisico (via rescaling g²)
├── tests/
│   ├── test_equilibrium_limit.py   <- g->0 => df/dx=0
│   ├── test_kernel_vs_naive.py     <- kernel vettorizzato vs naive
│   ├── test_jacobian.py            <- Jacobiano analitico vs differenze finite dirette
│   └── test_hohenegger_kernel.py   <- kernel ridotto vs integrale esatto di Hohenegger
├── benchmarks/
│   └── timing_notes.md        <- misure di speedup (vettorizzazione, Jacobiano, kernel)
├── plots/                     <- output degli script in scripts/
└── requirements.txt
```
