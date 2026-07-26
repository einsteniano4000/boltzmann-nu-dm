"""
Prototipo di codice per l'evoluzione delle distribuzioni di neutrini (f_nu)
e WIMP (f_phi) nell'universo primordiale, accoppiate all'equazione di
Friedmann, seguendo lo schema della tesi (Romano 2009), eqs. 3.94, 3.95, 3.102.

STATO ATTUALE:
- Roadmap punto 1 (correttezza fisica) fatto: dzdx implementa la 3.102
  completa (con F1, F2), collision_nu implementa la 3.95 vera (Fstat e
  fattori cinematici propri, non piu' l'opposto di df_phi/dx).
- Roadmap punto 2 (vettorizzazione) fatto: collision_phi/collision_nu
  usate dal solver sono ora vettorizzate su meshgrid (q,r) invece del
  doppio loop Python O(M^3); le versioni naive originali sono tenute come
  _collision_phi_naive/_collision_nu_naive, usate solo come ground truth
  in tests/test_kernel_vs_naive.py.
- Roadmap punto 3 (Jacobiano) fatto: rhs_jac fornisce la Jacobiana analitica
  vettorizzata al posto della stima per differenze finite di scipy (che a
  M=200 costava il 95% delle valutazioni rhs, vedi benchmarks/timing_notes.md
  -- ~17x piu' veloce end-to-end a quella risoluzione). Validata contro una
  Jacobiana a differenze finite dirette in tests/test_jacobian.py.
- Roadmap punto 4 (kernel angolare, Hohenegger arXiv:0806.3098) fatto:
  reduced_kernel sostituisce la valutazione collineare di amplitude_sq(s,t,u)
  (un solo angolo implicito) con la vera integrazione angolare, troncata a
  n+m<=2 nell'espansione (eq. 22) -- non solo un'ottimizzazione di
  performance ma un upgrade fisico reale, dato che prima non c'era alcuna
  integrazione angolare. Validato contro l'integrale numerico esatto di
  Hohenegger (eq. 72) in tests/test_hohenegger_kernel.py: le formule chiuse
  D^{n,m} (Appendice C) e la troncatura completa concordano con l'oracolo
  a ~1-3% (limite di precisione di dblquad vicino al bordo singolare del
  dominio, non della fisica) per l'ampiezza specifica di questo modulo
  (propagatore di Majorana, polo dentro il range cinematico accessibile).
- Resta da fare: fattore H omesso in entrambe le equazioni cinetiche
  (approssimazione preesistente, non nel punto 1 della roadmap); ordini
  superiori (n+m>2) richiederebbero i simboli di Wigner 3j/6j (eq. 45-47),
  non implementati per complessita'/rischio di trascrizione (vedi nota in
  testa alla sezione del kernel piu' sotto).

Architettura:
- Griglia di momenti comoventi y_i (fissa, uniforme)
- Stato: [f_phi(y_1..y_M), f_nu(y_1..y_M), z]
- RHS: calcola df_phi/dx, df_nu/dx (integrale di collisione, vettorizzato
        su meshgrid (q,r), kernel angolare ridotto Hohenegger) e dz/dx
        (Friedmann)
- Jacobiano: rhs_jac, analitico/vettorizzato (vedi commento in testa alla
  sezione "Jacobiana analitica" piu' sotto)
- Integratore: scipy.integrate.solve_ivp, method='BDF', jac=rhs_jac

Il collo di bottiglia strutturale residuo (come nel Fortran originale) resta
la necessita' di dedurre p dalla conservazione dell'energia via
interpolazione ad ogni valutazione (nota a piè di pagina 2 della tesi, cap.
3.9): O(M^2) per punto griglia. Il kernel ridotto (punto 4) aggiunge un
costo per differenze finite (9 valutazioni di amplitude_sq per punto
griglia, invece di 1) rispetto alla versione collineare -- vedi
benchmarks/timing_notes.md per l'impatto misurato sul tempo di
valutazione di rhs().
"""

import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import interp1d
from scipy.special import expit

# ------------------------------------------------------------------
# Parametri fisici (unita' naturali, scala di riferimento m_phi in MeV)
# ------------------------------------------------------------------
g      = 1e-3       # costante di accoppiamento (eq. 3.76)
m_phi  = 5.0         # massa WIMP (MeV)
m_N    = 8.0         # massa mediatore Majorana (MeV)
m_ref  = m_phi       # scala di massa di riferimento (adimensionalizzazione, eq. 3.86)

# ------------------------------------------------------------------
# Griglia dei momenti comoventi y = p*a  (tenere M basso finche' si valida)
# ------------------------------------------------------------------
M      = 40
y_max  = 20.0
y      = np.linspace(1e-2, y_max, M)
dy     = y[1] - y[0]

# ------------------------------------------------------------------
# Ampiezza di annichilazione |M_bar|^2 (eq. 3.84 della tesi)
# ------------------------------------------------------------------
def amplitude_sq(s, t, u):
    """Ampiezza quadra sommata sugli spin per phi phi -> nu nu (eq. 3.84)."""
    denom_t = t - m_N**2
    denom_u = u - m_N**2
    term1 = m_N**2 * s * (1.0/denom_t + 1.0/denom_u)**2
    term2 = (t*u - m_phi**4) * (1.0/denom_t - 1.0/denom_u)**2
    return 0.5 * g**2 * (term1 + term2)

# ------------------------------------------------------------------
# Kernel angolare ridotto D(k,p,q,r) (Hohenegger, arXiv:0806.3098) --
# roadmap punto 4.
#
# Sostituisce la valutazione collineare di amplitude_sq(s,t,u) (un solo
# punto cinematico, angolo implicito) con l'integrale angolare vero
# (eq. 9): |M|^2 viene espanso in serie di cos(theta_kq)^n cos(theta_kr)^m
# (eq. 22) e ogni D^{n,m} ha forma chiusa (eq. 54/B-1, Appendice C).
# Troncato a n+m<=2 (stesso ordine usato in letteratura precedente,
# Dolgov-Hansen-Semikoz 1997, citata in Hohenegger sez. 7): richiede solo
# D^{0,0}, D^{0,1}/D^{1,0}, D^{0,2}/D^{2,0}, D^{1,1}, tutte in forma chiusa
# (nessun simbolo di Wigner). I coefficienti di Taylor A_nm dell'ampiezza
# specifica di questo modulo sono ottenuti per differenze finite (non
# derivati a mano) attorno a cos(theta)=0 -- economico: O(1) valutazioni di
# amplitude_sq per punto griglia, non un integrale 2D.
#
# Le formule D^{n,m} sono state validate contro l'integrazione numerica
# diretta di Hohenegger (eq. 72, oracolo indipendente dall'Appendice C) --
# vedi tests/test_hohenegger_kernel.py. Una trascrizione iniziale
# dell'Appendice C conteneva due errori (esponente k^{n+m+1} dimenticato
# per D^{0,1}/D^{0,2}, e un fattore k mancante in f2 di D^{1,1}), scoperti
# proprio da questa validazione incrociata.
# ------------------------------------------------------------------
def _theta_kpqr(k, p, q, r):
    """Theta(k,p,q,r) = Theta(min(k+p,q+r) - max(|k-p|,|q-r|)), eq. 10."""
    lo = np.maximum(np.abs(k - p), np.abs(q - r))
    hi = np.minimum(k + p, q + r)
    diff = hi - lo
    return np.where(diff > 0.0, 1.0, np.where(diff == 0.0, 0.5, 0.0))

def _ramp(x):
    """R(x) = x*Theta(x) (funzione rampa, eq. 29)."""
    return np.where(x > 0.0, x, 0.0)

def _D00(k, p, q, r):
    """D^{0,0}(k,p,q,r), eq. B-2 (= eq. 31/50, validato)."""
    c1, c2, c3 = k + p - q - r, k - p + q - r, k - p - q + r
    th = _theta_kpqr(k, p, q, r)
    C = 2.0 * k
    return 0.5 * th / k * (-_ramp(c1) - _ramp(c2) - _ramp(c3) + C)

def _D01(k, p, q, r):
    """D^{0,1}(k,p,q,r), eq. B-3. D^{1,0}(k,p,q,r) = _D01(k,p,r,q)."""
    c1, c2, c3 = k + p - q - r, k - p + q - r, k - p - q + r
    th = _theta_kpqr(k, p, q, r)
    A = -1.0 / 12.0
    C = -4.0 * k**3
    f1, f2 = 6.0 * k * r, 3.0 * k - 3.0 * r
    B1 = f2 * c1 - c1**2 + f1
    B2 = f2 * c2 - c2**2 + f1
    f1b, f2b = 6.0 * k * (-r), 3.0 * k - 3.0 * (-r)
    B3 = f2b * c3 - c3**2 + f1b
    return A * th / (k**2 * r) * (B1 * _ramp(c1) + B2 * _ramp(c2) + B3 * _ramp(c3) + C)

def _D02(k, p, q, r):
    """D^{0,2}(k,p,q,r), eq. B-4. D^{2,0}(k,p,q,r) = _D02(k,p,r,q)."""
    c1, c2, c3 = k + p - q - r, k - p + q - r, k - p - q + r
    th = _theta_kpqr(k, p, q, r)
    A = 1.0 / 120.0
    C = 8.0 * k**3 * (2.0 * k**2 + 5.0 * r**2)
    f1 = -60.0 * k**2 * r**2
    f2 = -60.0 * k * r * (k - r)
    f3 = -20.0 * r**2 - 20.0 * k**2 + 60.0 * k * r
    f4 = -15.0 * r + 15.0 * k
    B1 = f2 * c1 + f3 * c1**2 + f4 * c1**3 - 3.0 * c1**4 + f1
    B2 = f2 * c2 + f3 * c2**2 + f4 * c2**3 - 3.0 * c2**4 + f1
    f1b = -60.0 * k**2 * r**2
    f2b = -60.0 * k * (-r) * (k + r)
    f3b = -20.0 * r**2 - 20.0 * k**2 - 60.0 * k * r
    f4b = 15.0 * r + 15.0 * k
    B3 = f2b * c3 + f3b * c3**2 + f4b * c3**3 - 3.0 * c3**4 + f1b
    return A * th / (k**3 * r**2) * (B1 * _ramp(c1) + B2 * _ramp(c2) + B3 * _ramp(c3) + C)

def _D11(k, p, q, r):
    """D^{1,1}(k,p,q,r), eq. B-8."""
    c1, c2, c3 = k + p - q - r, k - p + q - r, k - p - q + r
    th = _theta_kpqr(k, p, q, r)
    A = 1.0 / 120.0
    C = 4.0 * k**3 * (3.0 * k**2 + 5.0 * p**2 - 5.0 * q**2 - 5.0 * r**2)

    f1 = -60.0 * k**2 * q * r
    f2 = -30.0 * k * (-2.0 * q * r + k * q + k * r)
    f3 = 20.0 * k * q + 20.0 * k * r - 20.0 * q * r - 10.0 * k**2
    f4 = -5.0 * q - 5.0 * r + 5.0 * k
    B1 = f2 * c1 + f3 * c1**2 + f4 * c1**3 - c1**4 + f1

    f1_q = -60.0 * k**2 * (-q) * r
    f2_q = -30.0 * k * (-2.0 * (-q) * r + k * (-q) + k * r)
    f3_q = 20.0 * k * (-q) + 20.0 * k * r - 20.0 * (-q) * r - 10.0 * k**2
    f4_q = -5.0 * (-q) - 5.0 * r + 5.0 * k
    B2 = f2_q * c2 + f3_q * c2**2 + f4_q * c2**3 - c2**4 + f1_q

    f1_r = -60.0 * k**2 * q * (-r)
    f2_r = -30.0 * k * (-2.0 * q * (-r) + k * q + k * (-r))
    f3_r = 20.0 * k * q + 20.0 * k * (-r) - 20.0 * q * (-r) - 10.0 * k**2
    f4_r = -5.0 * q - 5.0 * (-r) + 5.0 * k
    B3 = f2_r * c3 + f3_r * c3**2 + f4_r * c3**3 - c3**4 + f1_r

    return A * th / (k**3 * q * r) * (B1 * _ramp(c1) + B2 * _ramp(c2) + B3 * _ramp(c3) + C)

def reduced_kernel(k, p, q, r, Ek, Eq, Er, mk, mq):
    """D(k,p,q,r) troncato a n+m<=2, per un processo k+p<->q+r dove k,p sono
    della stessa specie (massa mk) e q,r della stessa specie (massa mq).

    t,u dipendono da cos(theta_kq), cos(theta_kr) (eq. 20); t0,u0 sono i
    valori a cos=0, Tx,Uy le pendenze (lineari in cos), S0 il valore di s
    a cos=0 (dalla conservazione di energia-impulso, eq. 21). I coefficienti
    di Taylor A_nm di amplitude_sq(s,t,u) attorno a cos=0 sono presi per
    differenze finite centrate (stabile: amp2 e' liscia in cos(theta) salvo
    vicino ai poli del propagatore, che sono gia' un limite fisico noto
    indipendentemente da questa riduzione).
    """
    t0 = mk**2 + mq**2 - 2.0 * Ek * Eq
    u0 = mk**2 + mq**2 - 2.0 * Ek * Er
    Tx = 2.0 * k * q
    Uy = 2.0 * k * r
    S0 = 2.0 * mk**2 + 2.0 * mq**2 - t0 - u0

    h = 1e-3

    def amp2_at(cq, cr):
        t = t0 + Tx * cq
        u = u0 + Uy * cr
        s = S0 - Tx * cq - Uy * cr
        return amplitude_sq(s, t, u)

    f0 = amp2_at(0.0, 0.0)
    fq_p = amp2_at(h, 0.0)
    fq_m = amp2_at(-h, 0.0)
    fr_p = amp2_at(0.0, h)
    fr_m = amp2_at(0.0, -h)
    fqr_pp = amp2_at(h, h)
    fqr_pm = amp2_at(h, -h)
    fqr_mp = amp2_at(-h, h)
    fqr_mm = amp2_at(-h, -h)

    A00 = f0
    A10 = (fq_p - fq_m) / (2.0 * h)
    A01 = (fr_p - fr_m) / (2.0 * h)
    A20 = (fq_p - 2.0 * f0 + fq_m) / (2.0 * h**2)
    A02 = (fr_p - 2.0 * f0 + fr_m) / (2.0 * h**2)
    A11 = (fqr_pp - fqr_pm - fqr_mp + fqr_mm) / (4.0 * h**2)

    D00v = _D00(k, p, q, r)
    D01v = _D01(k, p, q, r)
    D10v = _D01(k, p, r, q)
    D02v = _D02(k, p, q, r)
    D20v = _D02(k, p, r, q)
    D11v = _D11(k, p, q, r)

    return A00 * D00v + A10 * D10v + A01 * D01v + A20 * D20v + A11 * D11v + A02 * D02v

# ------------------------------------------------------------------
# Energie sulla griglia
# ------------------------------------------------------------------
def E_nu(yv):
    return yv  # neutrini trattati come massless (approssimazione iniziale)

def E_phi(yv, x):
    mx = (m_phi/m_ref) * x
    return np.sqrt(yv**2 + mx**2)

# ------------------------------------------------------------------
# Integrale di collisione NAIVE per f_phi (schema eq. 3.94, semplificato)
# Processo: phi(k) + phi(p) <-> nu(q) + nu(r)
#
# Tenuta solo come riferimento (ground truth, stessa fisica ma doppio loop
# Python O(M^3) invece che vettorizzato) per il test di regressione
# tests/test_kernel_vs_naive.py -- non usata dal solver, vedi collision_phi.
# ------------------------------------------------------------------
def _collision_phi_naive(f_phi, f_nu, x, interp_phi):
    dfphi_dx = np.zeros(M)
    mx = (m_phi/m_ref) * x

    for i, yk in enumerate(y):
        Ek = E_phi(yk, x)
        acc = 0.0
        for jq, yq in enumerate(y):
            Eq = E_nu(yq)
            for jr, yr in enumerate(y):
                Er = E_nu(yr)
                Ep = Eq + Er - Ek
                if Ep < m_phi:
                    continue
                arg = Ep**2 - mx**2
                if arg < 0.0:
                    continue
                yp = np.sqrt(arg)
                if yp > y_max:
                    continue

                fp = interp_phi(yp)
                fk = f_phi[i]
                fq = f_nu[jq]
                fr = f_nu[jr]

                # fattore statistico (eq. 3.89), senza blocking/stim. per ora
                Fstat = fq * fr - fk * fp

                amp2 = reduced_kernel(yk, yp, yq, yr, Ek, Eq, Er, mx, 0.0)

                acc += Fstat * amp2 * yq * yr * dy * dy

        dfphi_dx[i] = acc / (64.0 * np.pi**3 * m_ref * Ek)

    return dfphi_dx

# ------------------------------------------------------------------
# Integrale di collisione per f_phi, VETTORIZZATO (stessa fisica di
# _collision_phi_naive, eq. 3.94) -- roadmap punto 2.
# Il loop su yk resta scalare (serve Ek prima di costruire yp), ma il
# doppio loop su (q,r) e' sostituito da broadcasting su meshgrid: O(M)
# iterazioni Python invece di O(M^3), ciascuna con operazioni NumPy O(M^2).
# ------------------------------------------------------------------
def collision_phi(f_phi, f_nu, x, interp_phi):
    dfphi_dx = np.zeros(M)
    mx = (m_phi / m_ref) * x

    YQ, YR = np.meshgrid(y, y, indexing='ij')
    FQ = np.broadcast_to(f_nu[:, None], (M, M))
    FR = np.broadcast_to(f_nu[None, :], (M, M))

    for i, yk in enumerate(y):
        Ek = E_phi(yk, x)
        fk = f_phi[i]

        Ep = YQ + YR - Ek
        mask = (Ep >= m_phi)
        arg = Ep**2 - mx**2
        mask &= (arg >= 0.0)
        yp = np.sqrt(np.where(mask, arg, 0.0))
        mask &= (yp <= y_max)

        fp = interp_phi(yp)
        Fstat = FQ * FR - fk * fp

        amp2 = reduced_kernel(yk, yp, YQ, YR, Ek, YQ, YR, mx, 0.0)

        contrib = np.where(mask, Fstat * amp2 * YQ * YR, 0.0)
        acc = contrib.sum() * dy * dy

        dfphi_dx[i] = acc / (64.0 * np.pi**3 * m_ref * Ek)

    return dfphi_dx

# ------------------------------------------------------------------
# Integrale di collisione NAIVE per f_nu (eq. 3.95, non piu' -df_phi/dx)
# Processo: phi(q) + phi(r) <-> nu(k) + nu(p)
#
# A differenza della 3.94, qui compare esplicitamente il fattore di spazio
# delle fasi (yq/Eq)(yr/Er): nella 3.94 q,r sono momenti di neutrino (E=y,
# quindi quel fattore vale identicamente 1 e sparisce dalla formula), mentre
# qui q,r sono momenti di WIMP (massivi, E != y) percio' il fattore resta.
# Anche Fstat e la condizione theta sono diverse (cinematica: qui e' k
# (nu, sulla griglia) ad essere fissato e p=Eq+Er-yk a essere ricavato dalla
# conservazione dell'energia, senza soglia di massa dato che nu e' massless).
#
# Tenuta solo come riferimento (ground truth) per il test di regressione
# tests/test_kernel_vs_naive.py -- non usata dal solver, vedi collision_nu.
# ------------------------------------------------------------------
def _collision_nu_naive(f_phi, f_nu, x, interp_nu):
    dfnu_dx = np.zeros(M)
    mx = (m_phi / m_ref) * x

    for i, yk in enumerate(y):
        acc = 0.0
        for jq, yq in enumerate(y):
            Eq = E_phi(yq, x)
            for jr, yr in enumerate(y):
                Er = E_phi(yr, x)
                yp = Eq + Er - yk
                if yp < 0.0:
                    continue
                if yp > y_max:
                    continue

                fp = interp_nu(yp)
                fk = f_nu[i]
                fq = f_phi[jq]
                fr = f_phi[jr]

                # fattore statistico (eq. 3.95): ruoli di fase/assorbimento
                # invertiti rispetto alla 3.89/3.94 (qui i bosoni fq,fr sono
                # negli stati iniziali, i fermioni fk,fp in quelli finali).
                Fstat = fq * fr * (1.0 - fk) * (1.0 - fp) - fk * fp * (1.0 + fq) * (1.0 + fr)

                amp2 = reduced_kernel(yk, yp, yq, yr, yk, Eq, Er, 0.0, mx)

                acc += Fstat * amp2 * (yq * yr) / (Eq * Er) * dy * dy

        dfnu_dx[i] = acc / (64.0 * np.pi**2 * m_ref * yk)

    return dfnu_dx

# ------------------------------------------------------------------
# Integrale di collisione per f_nu, VETTORIZZATO (stessa fisica di
# _collision_nu_naive, eq. 3.95) -- roadmap punto 2.
# ------------------------------------------------------------------
def collision_nu(f_phi, f_nu, x, interp_nu):
    dfnu_dx = np.zeros(M)
    mx = (m_phi / m_ref) * x

    YQ, YR = np.meshgrid(y, y, indexing='ij')
    EQ = E_phi(YQ, x)
    ER = E_phi(YR, x)
    FQ = np.broadcast_to(f_phi[:, None], (M, M))
    FR = np.broadcast_to(f_phi[None, :], (M, M))

    for i, yk in enumerate(y):
        fk = f_nu[i]

        yp = EQ + ER - yk
        mask = (yp >= 0.0) & (yp <= y_max)
        yp_safe = np.where(mask, yp, 0.0)

        fp = interp_nu(yp_safe)
        Fstat = FQ * FR * (1.0 - fk) * (1.0 - fp) - fk * fp * (1.0 + FQ) * (1.0 + FR)

        amp2 = reduced_kernel(yk, yp_safe, YQ, YR, yk, EQ, ER, 0.0, mx)

        contrib = np.where(mask, Fstat * amp2 * (YQ * YR) / (EQ * ER), 0.0)
        acc = contrib.sum() * dy * dy

        dfnu_dx[i] = acc / (64.0 * np.pi**2 * m_ref * yk)

    return dfnu_dx

# ------------------------------------------------------------------
# Funzioni F1, F2 per l'equazione di Friedmann (eq. 3.103, 3.104)
# Riscritte come e^u/(1+e^u)^2 = expit(u)*(1-expit(u)) (pdf logistica,
# numericamente stabile) per evitare overflow di exp/cosh a grandi u.
# ------------------------------------------------------------------
def _F1_integrand(w, tau):
    u = np.sqrt(w**2 + tau**2)
    s = expit(u)
    return w**2 * s * (1.0 - s)

def _F2_integrand(w, tau):
    u = np.sqrt(w**2 + tau**2)
    s = expit(u)
    return w**4 * s * (1.0 - s)

def F1_F2(tau):
    F1, _ = quad(_F1_integrand, 0.0, np.inf, args=(tau,))
    F2, _ = quad(_F2_integrand, 0.0, np.inf, args=(tau,))
    return F1, F2

# ------------------------------------------------------------------
# Equazione di Friedmann per z(x) -- eq. 3.102 completa
# ------------------------------------------------------------------
def dzdx(x, z, dfphi_dx, dfnu_dx):
    tau = x / z
    F1, F2 = F1_F2(tau)

    term_phi = np.trapezoid(dfphi_dx * y**2 * E_phi(y, x), y)
    term_nu  = np.trapezoid(dfnu_dx * y**3, y)

    numerator = (x / z) * F1 - term_phi / (4.0 * z**3) - 1.5 * term_nu / z**3
    denominator = (x**2 / z**2) * F1 + F2 + (2.0 / 15.0) * np.pi**4

    return numerator / denominator

# ------------------------------------------------------------------
# Jacobiana analitica vettorizzata (roadmap punto 3)
#
# Sostituisce la stima per differenze finite di scipy che, per uno stato di
# dimensione 2M+1, richiede ~2M+1 valutazioni aggiuntive di rhs() per ogni
# aggiornamento (misurato in benchmarks/timing_notes.md: 95% delle chiamate
# rhs a M=200 sono probing dello Jacobiano). amp2 (eq. 3.84) non dipende da
# f, quindi tutta la derivata viene da Fstat (bilineare/quadratica in f):
# - il blocco denso (accoppiamento phi<->nu tramite fq,fr sulla griglia) e'
#   esatto e vettorizzato via broadcasting, stesso costo O(M^2) per punto
#   griglia della valutazione di rhs;
# - il contributo dell'interpolazione lineare di fp (dedotto dalla
#   conservazione dell'energia) e' sparso -- al piu' 2 indici di griglia --
#   ed e' accumulato con scatter-add (np.add.at), replicando la stessa
#   convenzione lineare di interp1d(bounds_error=False, fill_value=0.0):
#   fuori dal dominio della griglia la derivata e' esattamente zero (fp e'
#   costante li'), non un'approssimazione.
# - il blocco d/dz e' l'unico calcolato a differenze finite, ma su dzdx()
#   direttamente (pochi ms, un paio di chiamate a F1_F2) e non sulle
#   costose collision_phi/collision_nu, dato che queste non dipendono da z.
# ------------------------------------------------------------------
def _interp_idx_frac(yp):
    """Indice inferiore e peso frazionario per l'interpolazione lineare su
    griglia y (uniforme), stessa convenzione di interp1d(kind='linear').
    in_domain=False fuori da [y[0], y[-1]]: li' fp e' costante (fill_value),
    quindi la sua derivata rispetto a qualunque f e' zero."""
    pos = (yp - y[0]) / dy
    idx = np.clip(np.floor(pos).astype(int), 0, M - 2)
    frac = np.clip(pos - idx, 0.0, 1.0)
    in_domain = (yp >= y[0]) & (yp <= y[-1])
    return idx, frac, in_domain

def jac_collision_phi(f_phi, f_nu, x):
    """A = d(dfphi_dx)/d(f_phi), B = d(dfphi_dx)/d(f_nu) (eq. 3.94)."""
    A = np.zeros((M, M))
    B = np.zeros((M, M))
    mx = (m_phi / m_ref) * x

    YQ, YR = np.meshgrid(y, y, indexing='ij')
    FQ = np.broadcast_to(f_nu[:, None], (M, M))
    FR = np.broadcast_to(f_nu[None, :], (M, M))

    for i, yk in enumerate(y):
        Ek = E_phi(yk, x)
        fk = f_phi[i]

        Ep = YQ + YR - Ek
        mask = (Ep >= m_phi)
        arg = Ep**2 - mx**2
        mask &= (arg >= 0.0)
        yp = np.sqrt(np.where(mask, arg, 0.0))
        mask &= (yp <= y_max)

        idx, frac, in_domain = _interp_idx_frac(yp)
        valid = mask & in_domain
        fp = np.where(valid, (1.0 - frac) * f_phi[idx] + frac * f_phi[idx + 1], 0.0)

        amp2 = reduced_kernel(yk, yp, YQ, YR, Ek, YQ, YR, mx, 0.0)
        M2 = np.where(mask, amp2 * YQ * YR, 0.0) * dy * dy

        S_i = np.sum(M2 * fp)

        # B[i,:]: M2[jq,jr] e' simmetrico (t,u si scambiano scambiando jq,jr
        # e amp2 e' simmetrica in t,u), quindi i due contributi (da fq e fr)
        # collassano in un fattore 2.
        Brow = 2.0 * (M2 @ f_nu)

        # A[i,:]: scatter della derivata di fp (interpolazione lineare)
        # rispetto a f_phi[j], pesata da -fk; termine diretto -S_i su j=i.
        w_lo = np.where(valid, M2 * (1.0 - frac), 0.0)
        w_hi = np.where(valid, M2 * frac, 0.0)
        Arow = np.zeros(M)
        np.add.at(Arow, idx.ravel(), w_lo.ravel())
        np.add.at(Arow, (idx + 1).ravel(), w_hi.ravel())
        Arow *= -fk
        Arow[i] += -S_i

        prefactor = 1.0 / (64.0 * np.pi**3 * m_ref * Ek)
        A[i, :] = prefactor * Arow
        B[i, :] = prefactor * Brow

    return A, B

def jac_collision_nu(f_phi, f_nu, x):
    """C = d(dfnu_dx)/d(f_phi), D = d(dfnu_dx)/d(f_nu) (eq. 3.95)."""
    C = np.zeros((M, M))
    D = np.zeros((M, M))
    mx = (m_phi / m_ref) * x

    YQ, YR = np.meshgrid(y, y, indexing='ij')
    EQ = E_phi(YQ, x)
    ER = E_phi(YR, x)
    FQ = np.broadcast_to(f_phi[:, None], (M, M))
    FR = np.broadcast_to(f_phi[None, :], (M, M))

    for i, yk in enumerate(y):
        fk = f_nu[i]

        yp = EQ + ER - yk
        mask = (yp >= 0.0) & (yp <= y_max)

        idx, frac, in_domain = _interp_idx_frac(yp)
        valid = mask & in_domain
        fp = np.where(valid, (1.0 - frac) * f_nu[idx] + frac * f_nu[idx + 1], 0.0)

        amp2 = reduced_kernel(yk, yp, YQ, YR, yk, EQ, ER, 0.0, mx)
        K = np.where(mask, amp2 * (YQ * YR) / (EQ * ER), 0.0) * dy * dy

        term1 = (1.0 - fk) * (1.0 - fp)
        term2 = -fk * fp

        # C[i,:]: K non e' simmetrico qui (t,u usano entrambe Eq, non
        # simmetrizzate su jq,jr) -- i due contributi (ruolo fq e ruolo fr)
        # vanno tenuti distinti.
        P = K * (term1 * FR + term2 * (1.0 + FR))
        Q = K * (term1 * FQ + term2 * (1.0 + FQ))
        Crow = P.sum(axis=1) + Q.sum(axis=0)

        # D[i,:]: termine diretto (delta i,j, da fk=f_nu[i]) + scatter da fp
        dFstat_dfk = -FQ * FR * (1.0 - fp) - fp * (1.0 + FQ) * (1.0 + FR)
        dFstat_dfp = -FQ * FR * (1.0 - fk) - fk * (1.0 + FQ) * (1.0 + FR)

        Rmat = K * dFstat_dfp
        w_lo = np.where(valid, Rmat * (1.0 - frac), 0.0)
        w_hi = np.where(valid, Rmat * frac, 0.0)
        Drow = np.zeros(M)
        np.add.at(Drow, idx.ravel(), w_lo.ravel())
        np.add.at(Drow, (idx + 1).ravel(), w_hi.ravel())
        Drow[i] += np.sum(K * dFstat_dfk)

        prefactor = 1.0 / (64.0 * np.pi**2 * m_ref * yk)
        C[i, :] = prefactor * Crow
        D[i, :] = prefactor * Drow

    return C, D

def rhs_jac(x, state):
    f_phi = state[0:M]
    f_nu  = state[M:2*M]
    z     = state[2*M]

    interp_phi = interp1d(y, f_phi, bounds_error=False, fill_value=0.0)
    interp_nu  = interp1d(y, f_nu, bounds_error=False, fill_value=0.0)
    dfphi_dx = collision_phi(f_phi, f_nu, x, interp_phi)
    dfnu_dx  = collision_nu(f_phi, f_nu, x, interp_nu)

    A, B = jac_collision_phi(f_phi, f_nu, x)
    C, D = jac_collision_nu(f_phi, f_nu, x)

    tau = x / z
    F1, F2 = F1_F2(tau)
    denom = (x**2 / z**2) * F1 + F2 + (2.0 / 15.0) * np.pi**4

    trapz_w = np.full(M, dy)
    trapz_w[0] *= 0.5
    trapz_w[-1] *= 0.5

    # dz/dx e' lineare in dfphi_dx, dfnu_dx: la derivata rispetto ai loro
    # coefficienti non dipende dal valore corrente degli array.
    w_phi_deriv = -trapz_w * y**2 * E_phi(y, x) / (4.0 * z**3 * denom)
    w_nu_deriv  = -1.5 * trapz_w * y**3 / (z**3 * denom)

    E_row = w_phi_deriv @ A + w_nu_deriv @ C
    F_row = w_phi_deriv @ B + w_nu_deriv @ D

    # d(dzdx)/dz: differenza finita centrata sulla sola dzdx (economica),
    # a dfphi_dx/dfnu_dx fissati -- corretta perche' questi non dipendono da z.
    h = 1e-6 * max(abs(z), 1.0)
    G = (dzdx(x, z + h, dfphi_dx, dfnu_dx) - dzdx(x, z - h, dfphi_dx, dfnu_dx)) / (2.0 * h)

    J = np.zeros((2 * M + 1, 2 * M + 1))
    J[0:M, 0:M] = A
    J[0:M, M:2*M] = B
    J[M:2*M, 0:M] = C
    J[M:2*M, M:2*M] = D
    J[2*M, 0:M] = E_row
    J[2*M, M:2*M] = F_row
    J[2*M, 2*M] = G

    return J

# ------------------------------------------------------------------
# RHS del sistema ODE completo
# ------------------------------------------------------------------
def rhs(x, state):
    f_phi = state[0:M]
    f_nu  = state[M:2*M]
    z     = state[2*M]

    interp_phi = interp1d(y, f_phi, bounds_error=False, fill_value=0.0)
    interp_nu  = interp1d(y, f_nu, bounds_error=False, fill_value=0.0)

    dfphi = collision_phi(f_phi, f_nu, x, interp_phi)
    dfnu  = collision_nu(f_phi, f_nu, x, interp_nu)

    dz = dzdx(x, z, dfphi, dfnu)

    return np.concatenate([dfphi, dfnu, [dz]])

# ------------------------------------------------------------------
# Condizioni iniziali: equilibrio termico
# ------------------------------------------------------------------
f_phi0 = 1.0 / (np.exp(E_phi(y, 1.0)) - 1.0 + 1e-12)  # bosone (Bose-Einstein)
f_nu0  = 1.0 / (np.exp(y) + 1.0)                       # fermione (Fermi-Dirac)
z0     = 1.0

state0 = np.concatenate([f_phi0, f_nu0, [z0]])

# ------------------------------------------------------------------
# Integrazione con metodo stiff (BDF)
# ------------------------------------------------------------------
if __name__ == "__main__":
    x_span = (1.0, 3.0)  # intervallo ridotto per il primo test di validazione
    sol = solve_ivp(rhs, x_span, state0, method='BDF', jac=rhs_jac,
                     rtol=1e-6, atol=1e-10, dense_output=False)
    print("Stato integrazione:", sol.status, "-", sol.message)
    print("Numero di valutazioni RHS:", sol.nfev)
    print("f_phi finale (primi 5 valori):", sol.y[0:5, -1])
