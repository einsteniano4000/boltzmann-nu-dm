# Timing notes

Misure fatte dopo la vettorizzazione (roadmap punto 2) del doppio loop di
collisione in `src/collision_prototype.py`. Confronto fra le implementazioni
naive (`_collision_phi_naive`, `_collision_nu_naive`, doppio loop Python
esplicito su q,r) e quelle vettorizzate (`collision_phi`, `collision_nu`,
broadcasting su meshgrid) usate ora dal solver. Macchina: Apple Silicon
(darwin), Python 3.14, best-of-3.

## M = 40 (griglia di validazione)

| funzione       | naive     | vettorizzata | speedup |
|----------------|-----------|--------------|---------|
| collision_phi  | 125.4 ms  | 1.26 ms      | ~100x   |
| collision_nu   | 181.0 ms  | 1.36 ms      | ~133x   |

`rhs()` (una valutazione completa: collision_phi + collision_nu + dzdx con
gli integrali F1,F2): **2.77 ms**.

## M = 200 (risoluzione usata nella tesi originale)

Non misurata la versione naive a M=200 (proiezione dal README: ~125x il
costo di M=40, cioè secondi per singola valutazione RHS -- la stessa
lentezza patologica del Fortran originale).

| funzione       | vettorizzata |
|----------------|--------------|
| collision_phi  | 77.2 ms      |
| collision_nu   | 88.4 ms      |

Risultato: la risoluzione della tesi (M=200), prima proibitiva per una
singola valutazione RHS, ora costa ~0.17s. Lo speedup misurato è coerente
con la stima 50-200x della roadmap.

## Nota

Questi tempi sono per singola valutazione dell'integrale di collisione, non
per un'integrazione `solve_ivp` completa. Il costo dominante di
un'integrazione end-to-end resta probabilmente lo Jacobiano stimato per
differenze finite da scipy (default per `method='BDF'` quando non si passa
`jac=`): per uno stato di dimensione 2M+1, questo richiede ~2M+1 valutazioni
RHS aggiuntive ad ogni aggiornamento di Jacobiano. Vedi roadmap punto 3.

## Jacobiano analitico vettorizzato (roadmap punto 3)

`sol.nfev` di scipy **non conta** le chiamate usate internamente per il
probing numerico dello Jacobiano (`num_jac` chiama la funzione bypassando il
contatore pubblico) -- misura fatta con un contatore proprio attorno a
`rhs()`, passato come `fun` a `solve_ivp`. Integrazione completa
`solve_ivp(method='BDF')` su x: 1 → 3, `rtol=1e-6, atol=1e-10`:

| M   | dim. stato | jac FD: tempo | jac FD: chiamate rhs | jac analitico: tempo | jac analitico: chiamate rhs | speedup |
|-----|-----------|---------------|-----------------------|-----------------------|------------------------------|---------|
| 10  | 21        | 0.030 s       | 62                    | 0.021 s               | 40                           | 1.4x    |
| 20  | 41        | 0.080 s       | 84                    | 0.040 s               | 38                           | 2.0x    |
| 40  | 81        | 0.366 s       | 127                   | 0.107 s               | 34                           | 3.4x    |
| 200 | 401       | 304.0 s       | 1704 (95% jacobiano)  | 17.76 s               | 99                           | **17.1x** |

Lo speedup cresce con M perche' il costo dello Jacobiano per differenze
finite scala come O(M) valutazioni rhs aggiuntive (una per componente dello
stato) mentre quello analitico resta O(1) valutazioni equivalenti (stesso
ordine di costo di una singola `rhs()`, vedi commento in testa a `rhs_jac`
in `collision_prototype.py`). Validato contro una Jacobiana a differenze
finite dirette (non quella interna di scipy) in `tests/test_jacobian.py`.

A M=200 la thesi originale (risoluzione target) passa da ~5 minuti a ~18
secondi per un'integrazione completa sull'intervallo di validazione x: 1→3.

## Kernel angolare ridotto Hohenegger (roadmap punto 4)

Misura fatta dopo aver sostituito la valutazione collineare di
`amplitude_sq(s,t,u)` con `reduced_kernel` (integrazione angolare vera,
troncata a n+m<=2, vedi commento in testa alla sezione del kernel in
`collision_prototype.py`). A M=40:

| funzione       | pre-Hohenegger (collineare) | con reduced_kernel | rapporto |
|----------------|------------------------------|---------------------|----------|
| collision_phi  | 1.26 ms                      | 22.19 ms            | ~18x     |
| collision_nu   | 1.36 ms                      | 21.95 ms            | ~16x     |
| rhs() completa | 2.77 ms                      | 45.75 ms            | ~17x     |

Il costo aggiuntivo viene dal calcolo dei coefficienti di Taylor A_nm per
differenze finite (9 valutazioni di `amplitude_sq` per punto griglia invece
di 1) usato per evitare di trascrivere a mano le derivate analitiche
dell'ampiezza specifica di questo modulo. `rhs()` resta comunque
ampiamente sotto il secondo a M=40; a M=200 il costo di `rhs()` da solo
(senza contare lo Jacobiano) sale di conseguenza di un fattore analogo
rispetto ai ~0.17s misurati subito dopo la vettorizzazione -- non
ri-misurato qui, ma un candidato naturale per un'ottimizzazione futura
(es. derivate analitiche invece di differenze finite, o uno stencil piu'
economico) se il costo end-to-end dovesse tornare a essere un collo di
bottiglia.

**Nota importante**: questo non e' un confronto "stessa fisica, piu' lento"
come per la vettorizzazione (punto 2) -- prima di questo punto
`collision_phi`/`collision_nu` non facevano *nessuna* integrazione
angolare (valutavano l'ampiezza a un singolo punto cinematico collineare).
Il costo aggiuntivo compra un upgrade fisico reale, non solo una
riscrittura equivalente.
