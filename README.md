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

Obiettivo di questa riscrittura: riprodurre lo stesso calcolo fisico in
Python (prototipazione/validazione) e poi eventualmente in un linguaggio
compilato (C/C++/Fortran moderno), risolvendo il problema di performance con
un approccio più moderno.

## Modello fisico

Lagrangiana di interazione (tesi, eq. 3.76):

```
L = g φ (N̄ ν_L + ν̄_L N)
```

- `φ`: WIMP, scalare reale neutro.
- `N`: fermione di Majorana pesante (mediatore).
- `ν_L`: neutrino standard, left-handed.

Processi rilevanti:
- annichilazione φφ ↔ νν (albero, canali t/u — tesi Fig. 3.3, eq. 3.84);
- massa radiativa di Majorana per ν_L generata a un loop (tesi Fig. 3.2, eq. 3.77) — non serve per l'evoluzione cinetica, ma fissa il legame mν–abbondanza DM (eq. 3.79).

Equazioni da risolvere (riferimenti agli eq. della tesi):
- Eq. cinetica per f_φ(x,y): 3.94
- Eq. cinetica per f_ν(x,y): 3.95
- Eq. di Friedmann per z(x): 3.102
- Metodo di discretizzazione a griglia (mesh method): 3.105–3.109
- Riduzione del kernel angolare in serie di funzioni di Bessel: 3.114–3.116
  (vedi riferimento Hohenegger sotto)

## Stato attuale del codice

`src/collision_prototype.py`: scheletro funzionante in Python
(numpy + scipy.integrate.solve_ivp, metodo BDF), con:
- griglia di momenti comoventi fissa;
- integrale di collisione calcolato in modo **naive** (doppio loop Python
  su q,r, con interpolazione per dedurre p dalla conservazione
  dell'energia — stesso problema descritto nella nota 2, cap. 3.9 della
  tesi);
- equazione di Friedmann per z(x): **implementata** con la 3.102 esatta
  (funzioni F1, F2 via `scipy.integrate.quad`, riscritte come
  `expit(u)*(1-expit(u))` per stabilità numerica);
- bilancio df_ν/dx: **corretto**, ora usa `collision_nu` (eq. 3.95 vera,
  con Fstat e fattori cinematici propri — incluso il fattore di spazio
  delle fasi `(yq/Eq)(yr/Er)` assente nella 3.94 perché lì q,r sono momenti
  di neutrino massless e quel fattore vale 1), non più `-df_φ/dx`;
- kernel angolare: `reduced_kernel` implementa la riduzione di Hohenegger
  (arXiv:0806.3098), troncata a n+m≤2 nell'espansione in
  cos(θ_kq)ⁿcos(θ_kr)ᵐ (eq. 22) — sostituisce la valutazione collineare
  di `amplitude_sq(s,t,u)` (un solo angolo implicito, **nessuna**
  integrazione angolare) con la vera integrazione sugli angoli; le formule
  chiuse D^{n,m} (Appendice C del paper) sono validate contro l'integrale
  numerico esatto di Hohenegger (eq. 72) in `tests/test_hohenegger_kernel.py`;
- il fattore H è omesso in entrambe le equazioni cinetiche (coerente con
  l'approssimazione già presente in `collision_phi` prima della correzione
  del punto 1 — non richiesto dalla roadmap);
- **test aggiunti**: `tests/test_equilibrium_limit.py` (g→0 ⇒ df/dx=0),
  `tests/test_kernel_vs_naive.py` (vettorizzato vs naive),
  `tests/test_jacobian.py` (Jacobiano analitico vs differenze finite dirette),
  `tests/test_hohenegger_kernel.py` (kernel ridotto vs integrale esatto).

**Benchmark già fatto**: con M=40 punti griglia, ~3.4 secondi per singola
valutazione del RHS (puro overhead Python, loop O(M³)). Con M=200
(risoluzione usata nella tesi originale) il costo scala come (200/40)³≈125,
riproducendo la lentezza patologica del Fortran originale.

## Roadmap (in ordine di priorità)

1. **Correttezza fisica prima di tutto** — ✅ fatto:
   - ✅ completata l'eq. di Friedmann (3.102) con F1, F2 esatti;
   - ✅ corretto il bilancio df_ν/dx (eq. 3.95 vera, non più il placeholder);
   - ✅ validato il limite noto g→0 ⇒ df/dx=0 (`tests/test_equilibrium_limit.py`).
2. **Vettorizzazione NumPy** del doppio loop di collisione (broadcasting su
   meshgrid) — ✅ fatto: `collision_phi`/`collision_nu` usate dal solver sono
   ora vettorizzate; le versioni naive originali sono state tenute come
   `_collision_phi_naive`/`_collision_nu_naive`, usate solo come ground
   truth in `tests/test_kernel_vs_naive.py`. Speedup misurato ~100-130x a
   M=40 (~180x a M=200), vedi `benchmarks/timing_notes.md` — nel range
   atteso, stessa fisica (verificato dal test di regressione).
3. **Jacobiano fornito al solver** invece di stimato per differenze finite
   — ✅ fatto: `rhs_jac` (Jacobiano analitico vettorizzato, non JAX) passato
   come `jac=` a `solve_ivp`. `amp2` non dipende da f quindi i blocchi densi
   (accoppiamento phi↔nu) sono esatti; il contributo sparso dell'interpolazione
   lineare di f al punto dedotto dalla conservazione dell'energia è incluso
   via scatter-add; solo il blocco d/dz usa una differenza finita centrata
   sulla economica `dzdx` (non sui costosi integrali collisionali, che non
   dipendono da z). Validato contro una Jacobiana a differenze finite dirette
   (non quella interna di scipy) in `tests/test_jacobian.py`. Speedup
   end-to-end misurato in `benchmarks/timing_notes.md`: ~17x a M=200 (da
   ~5 minuti a ~18 secondi per l'integrazione x:1→3), quota crescente con M
   perché il costo della stima per differenze finite scala come O(M)
   valutazioni RHS aggiuntive mentre quello analitico resta O(1).
4. **Riduzione analitica del kernel collisionale** (Hohenegger,
   arXiv:0806.3098) — ✅ fatto (troncato a n+m≤2): `reduced_kernel` in
   `src/collision_prototype.py` sostituisce la valutazione collineare di
   `amplitude_sq(s,t,u)` con la vera integrazione angolare (eq. 9), non
   solo un'ottimizzazione ma un upgrade fisico reale (prima non c'era
   *nessuna* integrazione angolare). Le formule chiuse D^{0,0}, D^{0,1}/D^{1,0},
   D^{0,2}/D^{2,0}, D^{1,1} (Appendice C del paper) sono validate contro
   l'integrale numerico esatto di Hohenegger (eq. 72, oracolo indipendente)
   in `tests/test_hohenegger_kernel.py` — durante la trascrizione questo
   confronto ha stanato due errori nell'Appendice C (esponente k^{n+m+1}
   dimenticato, fattore k mancante in un f_i di D^{1,1}). Per l'ampiezza
   specifica di questo modulo (propagatore di Majorana, polo dentro il
   range cinematico accessibile) il troncamento a n+m≤2 concorda con
   l'oracolo esatto a ~1-3%. Ordini superiori richiederebbero i simboli di
   Wigner 3j/6j (eq. 45-47) — non implementati (complessità/rischio di
   trascrizione non giustificato dal guadagno di precisione atteso).
   Costo: ~17x più lento di `collision_phi`/`collision_nu` pre-Hohenegger
   (differenze finite per i coefficienti di Taylor dell'ampiezza, 9
   valutazioni invece di 1 per punto griglia) — vedi
   `benchmarks/timing_notes.md`; candidato per un'ottimizzazione futura se
   necessario.
5. Valutare migrazione a linguaggio compilato solo se necessario dopo 1-4
   (spesso Python vettorizzato + Jacobiano è già sufficiente).

## Riferimenti da includere in docs/ (PDF forniti dall'autore)

Da aggiungere manualmente in `docs/` (non ancora allegati in questa sessione):

- **Tesi originale**: Romano, A. (2009) — file da aggiungere come
  `docs/romano_2009_tesi.pdf`.
- **Dolgov, Hansen, Semikoz** (1997), *"Non-Equilibrium Corrections to the
  Spectra of Massless Neutrinos in the Early Universe"*, Nucl. Phys. B503.
  arXiv: https://arxiv.org/abs/hep-ph/9703315 — usato per le distorsioni
  spettrali dei neutrini da annichilazione e+e-. File da aggiungere come
  `docs/dolgov_hansen_semikoz_1997.pdf`.
- **Hohenegger, A.** (2008), calcolo degli integrali angolari D(k,p,q,r)
  in serie di funzioni di Bessel. arXiv: https://arxiv.org/abs/0806.3098 —
  fonte diretta per il punto 4 della roadmap. File da aggiungere come
  `docs/hohenegger_2008.pdf`.

## Struttura di progetto consigliata

```
boltzmann-nu-dm/
├── README.md                  <- questo file (contesto per Claude Code)
├── docs/
│   ├── romano_2009_tesi.pdf
│   ├── dolgov_hansen_semikoz_1997.pdf
│   └── hohenegger_2008.pdf
├── src/
│   ├── collision_prototype.py <- fisica corretta (punto 1) e collisione
│   │                              vettorizzata (punto 2); naive tenuta come
│   │                              _*_naive per test di regressione
│   ├── grid.py                <- (da creare) definizione griglia, unità adimensionali
│   ├── kernel.py               <- (da creare) integrale/kernel di collisione
│   ├── friedmann.py            <- (da creare) eq. 3.102 completa
│   └── solver.py                <- (da creare) wrapper attorno a solve_ivp/SUNDIALS
├── tests/
│   ├── test_equilibrium_limit.py  <- verifica che senza interazione si resti
│   │                                  a Fermi-Dirac/Bose-Einstein
│   └── test_kernel_vs_naive.py    <- confronto kernel vettorizzato vs naive
│                                      (punto 2; da riusare anche dopo il
│                                      punto 4, kernel Bessel vs naive)
├── requirements.txt
└── benchmarks/
    └── timing_notes.md          <- log dei tempi misurati per M crescenti
```

## Note per Claude Code

- I due problemi di correttezza fisica del punto 1 della roadmap (Friedmann
  placeholder, bilancio df_ν/dx) sono stati corretti in
  `src/collision_prototype.py`; il test di equilibrio è in
  `tests/test_equilibrium_limit.py`.
- Priorità: **correttezza fisica > performance**. Prossimo passo naturale:
  punto 2 della roadmap (vettorizzazione NumPy del doppio loop
  collisionale), poi punto 3 (Jacobiano).
- I PDF in `docs/` sono materiale di riferimento per riprodurre formule
  esatte (in particolare Hohenegger per il kernel, Dolgov et al. per le
  distorsioni spettrali) — leggerli prima di implementare i punti 1 e 4
  della roadmap.
