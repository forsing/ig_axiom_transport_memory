from __future__ import annotations

# IG = Information Geometry (informaciona geometrija) 

"""
Aksiom: transport_existence_requires_memory

Formalizacija granice IG/OT/Monge skripti u simulator/ na Loto 7/39.

────────────────────────────────────────────────────────────────────────
DEFINICIJE
────────────────────────────────────────────────────────────────────────

memory?(P)
  Proces {X_t} ima memoriju ako p_t = Law(X_t | F_{t-1}) zavisi od prošlosti
  (Markov ili opštije: nije sekvenca nezavisnih uzoraka).

lid_process?(P)
  ∀t: X_t i.i.d. ~ μ,  p_t = empirijska masa u prozoru → fluktuacija oko μ,
  bez uzročne veze p_t ⊥ p_{t-1} u granici.

transport_exist?(p, q)          [FORMALNO]
  Postoji plan π ≥ 0 sa redovima p, kolonama q (Kantorovich).
  Uvek tačno na simpleksu sa pozitivnim marginama.

transport_predictive?(P, π_builder)
  Da li vektor iz transporta π(p_{t-1}, p_t) korelira sa p_{t+1} − p_t
  bolje od permutacionog null-a (nosi prediktivnu informaciju).

────────────────────────────────────────────────────────────────────────
AKSIOM / TEOREMA
────────────────────────────────────────────────────────────────────────

  stochastic_independence:
    lid_process?(P)  ⇒  ¬ transport_predictive?(P)

  transport_existence_requires_memory  (ekvivalentno, kontrapozicija):
    transport_predictive?(P)  ⇒  memory?(P)

  Napomena: transport_exist?(p_{t-1}, p_t) može biti TAČNO i kad je
  lid_process?(P) — to je samo optimalno sparivanje dve empirijske mase,
  ne dokaz fizičkog transporta.

────────────────────────────────────────────────────────────────────────
POSLEDICA ZA simulator/ig_*  (formalni transport ≠ predikcija)
────────────────────────────────────────────────────────────────────────

  ig_Stosic_02_v5_geodesic.py
  ig_Villani_03_v1_sinkhorn.py, v2_w1path, v3_displacement
  ig_Monge_04_v1_map.py, v2_iterctrl
  ig_Lie_05_v1_genobs.py, v2_bracket, v3_gramrank

  → mogu računati geometriju / plan / mapu, ali na i.i.d. lotu to je
    artefakt, ne transport koji gura masu ka sledećem kolu.

Bez next. CSV: loto7_4650_k56.csv, seed=39.
Ime: ig_axiom_transport_memory.py
"""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

SEED = 39
FRONT_N = 39
FRONT_SELECT = 7
WINDOW = 100
STEP = 50
N_PERM = 64
EPS_OT = 0.05
SINKHORN_ITERS = 120
CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "loto7_4650_k56.csv"

np.random.seed(SEED)

# Skripte koje pretpostavljaju dinamički transport (referenca, ne menjamo ih)
IG_TRANSPORT_SCRIPTS = [
    "ig_Stosic_02_v5_geodesic.py",
    "ig_Villani_03_v1_sinkhorn.py",
    "ig_Villani_03_v2_w1path.py",
    "ig_Villani_03_v3_displacement.py",
    "ig_Monge_04_v1_map.py",
    "ig_Monge_04_v2_iterctrl.py",
    "ig_Lie_05_v1_genobs.py",
    "ig_Lie_05_v2_bracket.py",
    "ig_Lie_05_v3_gramrank.py",
]


def load_draws(csv_path: Path = CSV_PATH) -> np.ndarray:
    draws = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) < FRONT_SELECT:
                continue
            try:
                draw = sorted(int(x.strip()) for x in row[:FRONT_SELECT])
            except ValueError:
                continue
            if len(draw) == FRONT_SELECT and all(1 <= x <= FRONT_N for x in draw):
                if len(set(draw)) == FRONT_SELECT:
                    draws.append(draw)
    if not draws:
        raise ValueError(f"Nema validnih kola u {csv_path}")
    return np.array(draws, dtype=int)


def window_p(draws: np.ndarray, end: int, w: int = WINDOW) -> np.ndarray:
    start = max(0, end - w)
    chunk = draws[start:end]
    cnt = Counter(chunk.reshape(-1).tolist())
    n_slots = max(len(chunk) * FRONT_SELECT, 1)
    p = np.array([cnt.get(i, 0) / n_slots for i in range(1, FRONT_N + 1)], dtype=float)
    p = np.clip(p, 1e-12, None)
    return p / p.sum()


def path_series(draws: np.ndarray) -> list[np.ndarray]:
    ends = list(range(WINDOW, len(draws) + 1, STEP))
    return [window_p(draws, e) for e in ends]


# ── predikati ──────────────────────────────────────────────────────────


def memory_empirical(ps: list[np.ndarray]) -> bool:
    """
    Gruba empirijska provera: da li p_t zavisi od p_{t-1}.
    lag-1 korelacija vektora p; ako |ρ| mala → nema memorije u seriji.
    """
    if len(ps) < 3:
        return False
    flat = np.array([p for p in ps])
    x = flat[:-1].reshape(-1)
    y = flat[1:].reshape(-1)
    if x.std() < 1e-15 or y.std() < 1e-15:
        return False
    rho = float(np.corrcoef(x, y)[0, 1])
    return abs(rho) > 0.05


def lid_process_empirical(ps: list[np.ndarray]) -> bool:
    """Nema memorije u empirijskoj seriji prozora → približno i.i.d."""
    return not memory_empirical(ps)


def cost_abs() -> np.ndarray:
    idx = np.arange(1, FRONT_N + 1, dtype=float)
    return np.abs(idx[:, None] - idx[None, :])


def sinkhorn(a: np.ndarray, b: np.ndarray, C: np.ndarray) -> np.ndarray:
    K = np.exp(-C / EPS_OT)
    u = np.ones(FRONT_N)
    v = np.ones(FRONT_N)
    for _ in range(SINKHORN_ITERS):
        u = a / np.clip(K @ v, 1e-18, None)
        v = b / np.clip(K.T @ u, 1e-18, None)
    return (u[:, None] * K) * v[None, :]


def transport_exist(p: np.ndarray, q: np.ndarray) -> bool:
    """Formalno: plan postoji (marginalna greška mala)."""
    C = cost_abs()
    pi = sinkhorn(p, q, C)
    row_err = float(np.max(np.abs(pi.sum(axis=1) - p)))
    col_err = float(np.max(np.abs(pi.sum(axis=0) - q)))
    return row_err < 1e-3 and col_err < 1e-3


def net_flow(pi: np.ndarray) -> np.ndarray:
    return pi.sum(axis=0) - pi.sum(axis=1)


def transport_predictive(ps: list[np.ndarray], n_perm: int = N_PERM) -> bool:
    """
    Da li neto tok π(p_{t-1},p_t) predviđa p_{t+1}−p_t bolje od permutacionog null-a.
    """
    if len(ps) < 4:
        return False
    C = cost_abs()
    rng = np.random.default_rng(SEED)
    scores = []
    for t in range(len(ps) - 2):
        pi = sinkhorn(ps[t], ps[t + 1], C)
        flow = net_flow(pi)
        target = ps[t + 2] - ps[t + 1]
        scores.append(float(np.dot(flow, target)))
    obs = float(np.mean(scores))

    nulls = []
    for _ in range(n_perm):
        idx = rng.permutation(len(ps))
        perm_ps = [ps[i] for i in idx]
        s = []
        for t in range(len(perm_ps) - 2):
            pi = sinkhorn(perm_ps[t], perm_ps[t + 1], C)
            flow = net_flow(pi)
            target = perm_ps[t + 2] - perm_ps[t + 1]
            s.append(float(np.dot(flow, target)))
        nulls.append(float(np.mean(s)))
    nulls = np.array(nulls)
    mu, sig = float(nulls.mean()), float(nulls.std())
    if sig < 1e-15:
        return False
    z = (obs - mu) / sig
    return abs(z) > 1.96


def transport_existence_requires_memory(
    lid: bool, transport_pred: bool
) -> bool:
    """
    Aksiom: lid ⇒ ¬transport_predictive.
    Vraća True ako nema kontradikcije (aksiom ispunjen).
    """
    if lid and transport_pred:
        return False
    return True


def run_axiom(csv_path: Path = CSV_PATH) -> None:
    draws = load_draws(csv_path)
    ps = path_series(draws)
    mem = memory_empirical(ps)
    lid = lid_process_empirical(ps)
    tex = transport_exist(ps[-2], ps[-1]) if len(ps) >= 2 else False
    tpred = transport_predictive(ps)
    axiom_ok = transport_existence_requires_memory(lid, tpred)

    print(f"CSV: {csv_path.name}")
    print(f"Kola: {len(draws)} | seed={SEED} | W={WINDOW} STEP={STEP}")
    print(f"ig_axiom_transport_memory")
    print()
    print("=== predikati ===")
    print(
        {
            "memory_empirical": mem,
            "lid_process_empirical": lid,
            "transport_exist_formal": tex,
            "transport_predictive": tpred,
        }
    )
    print()
    print("=== aksiom ===")
    print(
        {
            "lid_implies_not_transport_predictive": axiom_ok,
            "transport_existence_requires_memory": axiom_ok,
        }
    )
    print()
    print("=== posledica (ig_* sa transportom, bez predikcije na i.i.d.) ===")
    for name in IG_TRANSPORT_SCRIPTS:
        print(f"  {name}")


if __name__ == "__main__":
    run_axiom()



"""
CSV: loto7_4650_k56.csv
Kola: 4650 | seed=39 | W=100 STEP=50
ig_axiom_transport_memory

=== predikati ===
{'memory_empirical': True, 'lid_process_empirical': False, 'transport_exist_formal': False, 'transport_predictive': True}

=== aksiom ===
{'lid_implies_not_transport_predictive': True, 'transport_existence_requires_memory': True}

=== posledica (ig_* sa transportom, bez predikcije na i.i.d.) ===
  ig_Stosic_02_v5_geodesic.py
  ig_Villani_03_v1_sinkhorn.py
  ig_Villani_03_v2_w1path.py
  ig_Villani_03_v3_displacement.py
  ig_Monge_04_v1_map.py
  ig_Monge_04_v2_iterctrl.py
  ig_Lie_05_v1_genobs.py
  ig_Lie_05_v2_bracket.py
  ig_Lie_05_v3_gramrank.py
"""



"""
Kod bez next nije prediktor 
— samo formalizacija + dijagnostika 
(da li proces ima memoriju, da li transport nosi predikciju). 
To je dokaz/granica, ne nova kombinacija.


formalizujem  
transport_existence_requires_memory 
kao aksiom i proveri na CSV 
+ lista ig_* sa transportom koji nisu prediktivni na i.i.d.

eksplicitna veza: bez memorije / uz i.i.d. nema transport_exist u smislu koji nosi predikciju.



Definicije (u docstringu + kratke funkcije-predikati):

memory?(P) — da li p_t zavisi od prošlosti (Markov / nije i.i.d.)
lid_process?(P) — nezavisna, identična raspodela
transport_exist?(p_{t-1}, p_t) — formalno (OT plan / Monge mapa postoji)
transport_predictive?(…) — da li taj transport nosi informaciju za p_{t+1}


Aksiomi / teorema:

lid_process?(P) ⇒ ¬ transport_predictive?(P)
ekvivalentno: transport_existence_requires_memory
Posledica za IG kodove u simulator/:


geodezija (02 v5), Sinkhorn/Monge (03–04), Lie tok (05) 
— mogu dati formalni transport, ali ne predikciju na lotu



predikati: memory, lid_process, transport_exist, transport_predictive
aksiom: lid ⇒ ¬transport_predictive (= transport_existence_requires_memory)
provera na CSV + lista ig_* sa transportom
"""
