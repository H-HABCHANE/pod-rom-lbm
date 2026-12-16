"""Partie D : simulation fine ou grossière ? Apprentissage actif multi-fidélité orienté décision.

Même décision que la partie C (autoriser le fonctionnement si q <= s ; C_FA = 10, C_FF = 1) sur les
37 Re, mais deux fidélités de simulation :
  haute (H) : maillage 480 x 168, D = 24, coût 1 (83 s)
  basse (L) : maillage 240 x 84, D = 12, coût 0,096 (8,0 s), biaisée (+3,5 % sur q)
q est modélisée directement par processus gaussien (multifidelity.py) :
  « fine seule »  : un processus gaussien sur les simulations fines ;
  « multi-fidélité » : co-krigeage de Kennedy-O'Hagan, chaque étape choisit le Re ET la fidélité
                       qui maximisent la valeur de l'information par unité de coût.
Règle d'arrêt : simuler seulement si la valeur de l'information dépasse le coût de la simulation
(C_SIM = 0,1 pour une fine, comme en partie C ; 0,0096 pour une grossière).

Protocole : 20 tirages de 3 simulations fines initiales (les mêmes pour les deux méthodes ; la
multi-fidélité paie en plus les 3 grossières aux mêmes Re), puis acquisitions jusqu'à un coût total
de 8 simulations fines.

Entrées : data/fields.npz, data/fields_lf.npz (python prepare_data.py)
Sorties : results/mf_*_{a,b}.csv, figures/d*_capteur_{a,b}.png
Exécuter : python multifidelity_learning.py   (environ 15 min sur 8 cœurs)
"""

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import time
import warnings
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from active import bayes_action, realized_cost
from multifidelity import MFGP

warnings.filterwarnings("ignore")
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)


def sensor(path, dy):
    """q(Re) : RMS de vorticité moyenne dans une fenêtre D x D à 6 D en aval et dy D de l'axe, en
    unités du maillage fin (la vorticité en unités de réseau varie comme 1 / pas d'espace, d'où le
    facteur D / 24)."""
    d = np.load(path)
    m = json.loads(str(d["meta"]))
    xc, yc, D = m["xc"], m["yc"], m["diameter"]
    y0 = int(yc + dy * D)
    box = np.zeros(d["solid"].shape, bool)
    box[y0 - D // 2: y0 + D // 2, xc + 6 * D - D // 2: xc + 6 * D + D // 2] = True
    box &= ~d["solid"]
    return d["re"], d["rms"][:, box].mean(axis=1) * (D / 24)


# Capteur A : sur l'axe (celui de la partie C), q croît presque linéairement avec Re.
# Capteur B : 1,5 D à côté de l'axe, dans la couche cisaillée : q passe par un maximum vers Re = 92,
#             le seuil est franchi deux fois et la zone interdite est un intervalle.
SENSORS = {"A": (0.0, 0.0032), "B": (1.5, 0.00097)}
DATA = {}
for name, (dy, s) in SENSORS.items():
    RE, qh = sensor("data/fields.npz", dy)
    RE_L, ql = sensor("data/fields_lf.npz", dy)
    assert np.allclose(RE, RE_L) and len(RE) == 37
    DATA[name] = (qh, ql, s)
COST = {1: 1.0, 0: 7.964 / 83.27}         # temps mesurés (sweep_lf.log, sweep.log), seul sur 4 cœurs
C_SIM = 0.1
N0, BUDGET, SEEDS = 3, 8.0, 20


def state(model, hf_sel, QH, S):
    mu, sd = model.predict(RE, 1)
    allow = bayes_action(mu, sd, S)
    rest = np.setdiff1d(np.arange(37), hf_sel)
    z = (QH[rest] - mu[rest]) / sd[rest]
    return int((allow != (QH <= S)).sum()), float(realized_cost(allow, QH, S).sum()), z


def run(method, seed, sensor_name="A"):
    QH, QL, S = DATA[sensor_name]
    rng = np.random.default_rng(seed)
    hf = list(rng.choice(37, N0, replace=False))
    lf = list(hf) if method == "multi-fidélité" else []
    spent = N0 * COST[1] + len(lf) * COST[0]
    th, rows, zs, stop = None, [], [], None
    while True:
        x = np.r_[RE[lf], RE[hf]]
        f = np.r_[np.zeros(len(lf), int), np.ones(len(hf), int)]
        y = np.r_[QL[lf], QH[hf]]
        model = MFGP(mf=(method == "multi-fidélité"), restarts=3, seed=seed).fit(x, f, y, th_init=th)
        th = model.th
        wrong, cost, z = state(model, hf, QH, S)
        rows.append((spent, len(hf), len(lf), wrong, cost))
        zs.append(z)
        # candidats : Re pas encore simulés à cette fidélité
        cand = [(i, 1) for i in range(37) if i not in hf]
        if method == "multi-fidélité":
            cand += [(i, 0) for i in range(37) if i not in lf]
        cand = [(i, fi) for i, fi in cand if spent + COST[fi] <= BUDGET + 1e-9]
        if not cand:
            break
        ci = np.array([c[0] for c in cand]); cf = np.array([c[1] for c in cand])
        voi = model.value_of_information(RE[ci], cf, RE, S)
        cost_c = np.array([COST[fi] for fi in cf])
        if stop is None and np.all(voi < C_SIM * cost_c):
            stop = len(rows) - 1                      # la règle d'arrêt se serait arrêtée ici
        j = int(np.argmax(voi / cost_c))
        (hf if cf[j] == 1 else lf).append(int(ci[j]))
        spent += COST[cf[j]]
    return np.array(rows), zs, stop, (hf, lf), model.rho if model.mf else np.nan


def at_budget(rows, b):
    """État après la dernière acquisition dont le coût cumulé ne dépasse pas b."""
    k = np.searchsorted(rows[:, 0], b + 1e-9) - 1
    return rows[max(k, 0)]


def report(sensor_name, out, t0):
    QH, QL, S = DATA[sensor_name]
    sfx = sensor_name.lower()
    methods = ["fine seule", "multi-fidélité"]
    out = {(m, s): out[(m, s, sensor_name)] for m in methods for s in range(SEEDS)}
    print(f"\n=== capteur {sensor_name} ===")
    print(f"q fine de {QH.min():.5f} à {QH.max():.5f}, grossière / fine = {np.mean(QL / QH):.3f} en moyenne ; "
          f"coût d'une grossière = {COST[0]:.3f} fine ; {int((QH > S).sum())} Re interdits sur 37")
    wrong_lf = int(((QL <= S) != (QH <= S)).sum())
    cost_lf = float(realized_cost(QL <= S, QH, S).sum())
    print(f"décider sur les 37 simulations grossières seules (coût {37 * COST[0]:.2f}) : "
          f"{wrong_lf} décisions fausses, coût {cost_lf:.0f}")

    budgets = np.arange(3.0, BUDGET + 1e-9, 0.5)
    curves = {}
    with open(f"results/mf_curves_{sfx}.csv", "w") as fcsv:
        fcsv.write("methode,budget,decisions_fausses_moy,cout_decision_moy,n_fines_moy,n_grossieres_moy,"
                   "tirages_sans_erreur\n")
        for m in methods:
            A = np.array([[at_budget(out[(m, s)][0], b) for b in budgets] for s in range(SEEDS)])
            curves[m] = A
            for k, b in enumerate(budgets):
                fcsv.write(f"{m},{b:.1f},{A[:, k, 3].mean():.4g},{A[:, k, 4].mean():.4g},{A[:, k, 1].mean():.3g},"
                           f"{A[:, k, 2].mean():.3g},{int((A[:, k, 3] == 0).sum())}/{SEEDS}\n")
    for m in methods:
        A = curves[m]
        for b in (4.0, 5.0, 6.0, 8.0):
            k = int(np.argmin(np.abs(budgets - b)))
            print(f"{m:15s} budget {b:.0f} : {A[:, k, 3].mean():.2f} décisions fausses (coût {A[:, k, 4].mean():.2f}), "
                  f"{(A[:, k, 3] == 0).sum()}/{SEEDS} tirages sans erreur, "
                  f"{A[:, k, 1].mean():.1f} fines + {A[:, k, 2].mean():.1f} grossières")

    # Calibration de q_H sur les Re sans simulation fine
    with open(f"results/mf_calibration_{sfx}.csv", "w") as fcsv:
        fcsv.write("methode,couverture_1sigma,couverture_2sigma,n_predictions\n")
        for m in methods:
            z = np.abs(np.concatenate([zz for s in range(SEEDS) for zz in out[(m, s)][1]]))
            fcsv.write(f"{m},{(z <= 1).mean():.4f},{(z <= 2).mean():.4f},{len(z)}\n")
            print(f"calibration {m:15s} |z|<=1 {100 * (z <= 1).mean():.0f} % (68), |z|<=2 {100 * (z <= 2).mean():.0f} % (95)")

    # Règle d'arrêt
    with open(f"results/mf_stopping_{sfx}.csv", "w") as fcsv:
        fcsv.write("methode,cout_moy_a_l_arret,decisions_fausses_moy,tirages_avec_erreur,n_fines_moy,n_grossieres_moy\n")
        for m in methods:
            R = [out[(m, s)][0][out[(m, s)][2] if out[(m, s)][2] is not None else -1] for s in range(SEEDS)]
            R = np.array(R)
            fcsv.write(f"{m},{R[:, 0].mean():.3f},{R[:, 3].mean():.3f},{int((R[:, 3] > 0).sum())}/{SEEDS},"
                       f"{R[:, 1].mean():.2f},{R[:, 2].mean():.2f}\n")
            print(f"arrêt {m:15s} coût {R[:, 0].mean():.2f}, {R[:, 3].mean():.2f} décisions fausses, "
                  f"{(R[:, 3] > 0).sum()}/{SEEDS} tirages avec erreur, {R[:, 1].mean():.1f} fines + {R[:, 2].mean():.1f} grossières")
    rhos = [out[("multi-fidélité", s)][4] for s in range(SEEDS)]
    print(f"rho estimé (fin de budget) : {np.mean(rhos):.3f} ± {np.std(rhos):.3f}")

    # Figures
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for m in methods:
        ax.plot(budgets, curves[m][:, :, 4].mean(axis=0), "o-", ms=3, label=m)
    ax.axhline(cost_lf, color="gray", ls=":", label=f"37 grossières seules (coût {37 * COST[0]:.1f})")
    ax.set(xlabel="coût de simulation dépensé (en simulations fines)", ylabel="coût réel des 37 décisions",
           title=f"capteur {sensor_name} : fine seule contre multi-fidélité")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"figures/d1_decision_capteur_{sfx}.png", dpi=150)

    hf, lf = out[("multi-fidélité", 0)][3]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(RE, 1e3 * QH, "k-", lw=1, label="fine (vérité)")
    ax.plot(RE, 1e3 * QL, "--", color="gray", lw=1, label="grossière")
    ax.plot(RE[lf], 1e3 * QL[lf], "s", mfc="none", mec="tab:blue", label="grossières lancées")
    ax.plot(RE[hf], 1e3 * QH[hf], "ro", label="fines lancées")
    ax.axhline(1e3 * S, color="r", ls=":", lw=0.8, label="seuil")
    ax.set(xlabel="Re", ylabel="q (x 1e-3)", title=f"capteur {sensor_name}, multi-fidélité, tirage 0")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"figures/d2_choix_fidelite_capteur_{sfx}.png", dpi=150)



def main():
    t0 = time.time()
    jobs = [(m, s, c) for c in SENSORS for m in ["fine seule", "multi-fidélité"] for s in range(SEEDS)]
    with Pool(os.cpu_count()) as pool:
        out = dict(zip(jobs, pool.starmap(run, jobs)))
    for c in SENSORS:
        report(c, out, t0)
    print(f"terminé en {time.time() - t0:.0f} s")

if __name__ == "__main__":
    main()
