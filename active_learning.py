"""Partie C : quelles simulations lancer ? Précision du champ contre qualité de la décision.

Réservoir : 37 simulations LBM (Re = 60, 62,5, ..., 150), toutes calculées à l'avance pour connaître
la vérité, mais qu'une stratégie ne « voit » qu'après les avoir choisies.
Champ prédit : RMS de vorticité. Grandeur de décision q(Re) : fluctuation moyenne dans une fenêtre
D x D centrée 6 diamètres en aval du cylindre (un capteur ou une structure placée dans le sillage).
Décision en chacun des 37 Re : autoriser le fonctionnement si q <= s (C_FA = 10, C_FF = 1).

Protocole : 20 tirages de 3 simulations initiales au hasard, puis chaque stratégie ajoute une
simulation à la fois jusqu'à 15. À chaque étape : erreur du champ sur les 37 Re, coût réel des
décisions sur les 37 Re, calibration de l'incertitude de q sur les Re non simulés.

Entrée : data/fields.npz (python prepare_data.py après scripts/run_sweep.sh)
Sorties : results/active_{curves,summary,calibration,stopping}.csv, figures/c*_*.png
Durée : environ 15 min sur 8 cœurs (les deux variantes de l'incertitude, 200 tirages chacune)
Exécuter : python active_learning.py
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
from sklearn.exceptions import ConvergenceWarning

from active import STRATEGIES, QoIModel, bayes_action, bayes_risk, realized_cost
from pod import relative_error

warnings.filterwarnings("ignore", category=ConvergenceWarning)
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

d = np.load("data/fields.npz")
re_all, solid = d["re"], d["solid"]
meta = json.loads(str(d["meta"]))
fluid = ~solid.ravel()
ny, nx = solid.shape
F = d["rms"].reshape(len(re_all), -1)[:, fluid].T       # (n_points, 37)
assert len(re_all) == 37 and np.allclose(np.diff(re_all), 2.5), re_all

# Capteur : fenêtre D x D, 6 D en aval du centre du cylindre, sur l'axe
xc, yc, D = meta["xc"], meta["yc"], meta["diameter"]
box = np.zeros((ny, nx), bool)
box[yc - D // 2: yc + D // 2, xc + 6 * D - D // 2: xc + 6 * D + D // 2] = True
w = box.ravel()[fluid].astype(float)
w /= w.sum()
q_true = w @ F
S = 0.0032                                              # seuil (limite fictive de fatigue)
crit = np.interp(S, q_true, re_all)
print(f"q de {q_true.min():.5f} à {q_true.max():.5f} ; seuil {S} franchi à Re = {crit:.1f}")

N0, N_MAX, SEEDS = 3, 15, 20
C_SIM = 0.1     # coût d'une simulation, dans l'unité des pertes de décision (règle d'arrêt)
LEVELS = np.array([0.6827, 0.9545])                     # 1 et 2 écarts-types


def evaluate(model, sel):
    rest = np.setdiff1d(np.arange(len(re_all)), sel)
    err = relative_error(F[:, rest], model.field(re_all[rest])).mean()   # sur les Re non simulés
    mu, sd = model.qoi(re_all)
    allow = bayes_action(mu, sd, S)
    cost = realized_cost(allow, q_true, S).sum()
    wrong = int((allow != (q_true <= S)).sum())
    risk = bayes_risk(mu, sd, S).sum()
    z = (q_true[rest] - mu[rest]) / sd[rest]
    return err, cost, wrong, risk, z


def run(strategy, seed, model_error=True):
    rng = np.random.default_rng(seed)
    sel = list(rng.choice(len(re_all), N0, replace=False))
    rows, zs, stop_n, voi_hist = [], [], None, []
    while True:
        model = QoIModel(re_all[sel], F[:, sel], w, model_error=model_error)
        err, cost, wrong, risk, z = evaluate(model, sel)
        rows.append((len(sel), err, cost, wrong, risk, model.k))
        zs.append((len(sel), z))
        cand = np.setdiff1d(np.arange(len(re_all)), sel)
        if len(sel) == N_MAX:
            break
        # règle d'arrêt : simuler seulement si la meilleure valeur de l'information dépasse C_SIM
        best_voi = model.value_of_information(re_all[cand], re_all, S).max()
        voi_hist.append(best_voi)
        if stop_n is None and best_voi < C_SIM:
            stop_n = len(sel)
        i = STRATEGIES[strategy](model, re_all[cand], re_all, S, rng)
        sel.append(int(cand[i]))
    return np.array(rows), zs, sel, stop_n


def n_all_right(rows):
    """Premier budget à partir duquel les 37 décisions sont justes jusqu'à 15 simulations."""
    wrong = rows[:, 3]
    for j in range(len(wrong)):
        if np.all(wrong[j:] == 0):
            return int(rows[j, 0])
    return np.nan


def main():
    t0 = time.time()
    jobs = [(name, seed, me) for me in (True, False) for name in STRATEGIES for seed in range(SEEDS)]
    with Pool(os.cpu_count()) as pool:       # un tirage par processus, BLAS sur 1 fil
        out = dict(zip(jobs, pool.starmap(run, jobs)))
    ns = np.arange(N0, N_MAX + 1)
    cal = open("results/active_calibration.csv", "w")
    cal.write("terme_troncature,strategie,n_sim,couverture_1sigma,couverture_2sigma,n_predictions\n")
    stp = open("results/active_stopping.csv", "w")
    stp.write("terme_troncature,strategie,c_sim,n_sim_moy_a_l_arret,decisions_fausses_a_l_arret,"
              "cout_decision_a_l_arret,tirages_arretes_avec_erreur\n")
    for me in (True, False):
        results, z_all, stops, picks = {}, {}, {}, {}
        for name in STRATEGIES:
            R, Z, ST, P = [], [], [], []
            for seed in range(SEEDS):
                rows, zs, sel, stop_n = out[(name, seed, me)]
                R.append(rows); Z.extend(zs); ST.append(stop_n); P.append(sel)
            results[name], z_all[name], stops[name], picks[name] = np.array(R), Z, ST, P
        tag = "avec" if me else "sans"
        print(f"\n=== incertitude de q {tag} terme de troncature POD ===")
        if me:
            res_main, picks_main = results, picks
            with open("results/active_curves.csv", "w") as f:
                f.write("strategie,n_sim,erreur_champ_moy,erreur_champ_std,cout_decision_moy,cout_decision_std,"
                        "decisions_fausses_moy,risque_predit_moy\n")
                for name, R in results.items():
                    for j, n in enumerate(ns):
                        f.write(f"{name},{n},{R[:, j, 1].mean():.6g},{R[:, j, 1].std():.6g},{R[:, j, 2].mean():.6g},"
                                f"{R[:, j, 2].std():.6g},{R[:, j, 3].mean():.6g},{R[:, j, 4].mean():.6g}\n")
            with open("results/active_summary.csv", "w") as f:
                f.write("strategie,erreur_champ_n6,erreur_champ_n10,decisions_fausses_n5,decisions_fausses_n6,"
                        "cout_n5,cout_n6,n_sim_pour_37_decisions_justes_moy,n_sim_pour_37_decisions_justes_max\n")
                for name, R in results.items():
                    nr = [n_all_right(r) for r in R]
                    f.write(f"{name},{R[:, 3, 1].mean():.5f},{R[:, 7, 1].mean():.5f},{R[:, 2, 3].mean():.3f},"
                            f"{R[:, 3, 3].mean():.3f},{R[:, 2, 2].mean():.3f},{R[:, 3, 2].mean():.3f},"
                            f"{np.mean(nr):.2f},{np.max(nr):.0f}\n")
                    print(f"{name:26s} champ n=6 {100 * R[:, 3, 1].mean():.2f} %, n=10 {100 * R[:, 7, 1].mean():.2f} % ; "
                          f"décisions fausses n=5 {R[:, 2, 3].mean():.2f}, n=6 {R[:, 3, 3].mean():.2f} ; "
                          f"37 décisions justes dès {np.mean(nr):.1f} simulations (pire {np.max(nr):.0f})")
        for name, Z in z_all.items():
            for lo, hi in [(3, 5), (6, 9), (10, 15)]:
                z = np.concatenate([zz for n, zz in Z if lo <= n <= hi])
                cov = [(np.abs(z) <= k).mean() for k in (1, 2)]
                cal.write(f"{tag},{name},{lo}-{hi},{cov[0]:.4f},{cov[1]:.4f},{len(z)}\n")
            zz = np.concatenate([z for _, z in Z])
            print(f"calibration {name:26s} |z|<=1 {100 * (np.abs(zz) <= 1).mean():3.0f} % (68 attendu), "
                  f"|z|<=2 {100 * (np.abs(zz) <= 2).mean():3.0f} % (95 attendu)")
        for name, R in results.items():
            idx = [(i, s) for i, s in enumerate(stops[name]) if s is not None]
            n_stop = np.mean([s if s is not None else N_MAX for s in stops[name]])
            w_stop = np.mean([R[i, (s if s is not None else N_MAX) - N0, 3] for i, s in enumerate(stops[name])])
            c_stop = np.mean([R[i, (s if s is not None else N_MAX) - N0, 2] for i, s in enumerate(stops[name])])
            bad = sum(R[i, (s if s is not None else N_MAX) - N0, 3] > 0 for i, s in enumerate(stops[name]))
            stp.write(f"{tag},{name},{C_SIM},{n_stop:.3g},{w_stop:.3g},{c_stop:.4g},{bad}/{SEEDS}\n")
            print(f"arrêt {name:26s} après {n_stop:.1f} simulations, {w_stop:.2f} décisions fausses, "
                  f"{bad}/{SEEDS} tirages arrêtés avec au moins une erreur")
    cal.close(); stp.close()
    results, picks = res_main, picks_main

    # ---- figures ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, R in results.items():
        ax[0].semilogy(ns, 100 * R[:, :, 1].mean(axis=0), "o-", ms=3, label=name)
        ax[1].plot(ns, R[:, :, 2].mean(axis=0), "o-", ms=3, label=name)
    ax[0].set(xlabel="nombre de simulations", ylabel="erreur L2 du champ RMS (%)",
              title="précision du champ (Re non simulés)")
    ax[1].set(xlabel="nombre de simulations", ylabel="coût réel des 37 décisions",
              title=f"qualité de la décision (C_FA = 10, C_FF = 1)")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("figures/c1_precision_vs_decision.png", dpi=150)

    # Un tirage, 7 simulations : où chaque stratégie a-t-elle simulé ?
    seed, n_show = 0, 7
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for a, name in zip(axes, ["incertitude sur le champ", "valeur de l'information"]):
        sel = picks[name][seed][:n_show]
        model = QoIModel(re_all[sel], F[:, sel], w)
        mu, sd = model.qoi(re_all)
        a.fill_between(re_all, 1e3 * (mu - 2 * sd), 1e3 * (mu + 2 * sd), alpha=0.25, label="GP, 2 écarts-types")
        a.plot(re_all, 1e3 * mu, lw=1)
        a.plot(re_all, 1e3 * q_true, "k.", ms=4, label="vérité (37 simulations)")
        a.plot(re_all[sel[:N0]], 1e3 * q_true[sel[:N0]], "s", mfc="none", mec="gray", ms=8, label="3 initiales")
        a.plot(re_all[sel[N0:]], 1e3 * q_true[sel[N0:]], "ro", ms=6, label="choisies")
        a.axhline(1e3 * S, color="r", ls="--", lw=0.8, label="seuil")
        a.set(xlabel="Re", title=f"{name} : {n_show} simulations")
    axes[0].set_ylabel("q (x 1e-3)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("figures/c2_choix_des_simulations.png", dpi=150)
    print(f"terminé en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
