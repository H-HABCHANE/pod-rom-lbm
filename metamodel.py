"""Partie B : métamodèle paramétrique Re -> champ, par POD + régression.

Les champs cibles sont le champ moyen et le champ RMS (fluctuations) de vorticité.
Entraînement sur Re = 60, 70, ..., 150 ; test sur Re = 65, 85, 105, 125, 145, jamais vus.

Entrée : data/fields.npz, data/sweep.log (temps de simulation)
Sorties : results/metamodel_*.csv, figures/b*_*.png
Exécuter : python metamodel.py
"""

import os
import re as regex
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pod import POD, GaussianProcess, LinearInterp, Metamodel, Polynomial, RBFInterp, relative_error

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

d = np.load("data/fields.npz")
re_all, solid = d["re"], d["solid"]
fluid = ~solid.ravel()
ny, nx = solid.shape
train = np.isin(re_all, np.arange(60, 151, 10))
test = np.isin(re_all, [65, 85, 105, 125, 145])  # les autres Re servent à active_learning.py
p_tr, p_te = re_all[train], re_all[test]
print("Re entraînement :", p_tr.astype(int), " Re test :", p_te.astype(int))

REGRESSORS = [LinearInterp, lambda: Polynomial(3), RBFInterp, GaussianProcess]
K_LIST = list(range(1, 10))  # 10 champs centrés : au plus 9 modes non nuls


def fields(name):
    F = d[name].reshape(len(re_all), -1)[:, fluid].T  # (n_points, n_re)
    return F[:, train], F[:, test]


def to_image(v):
    img = np.full(ny * nx, np.nan)
    img[fluid] = v
    return img.reshape(ny, nx)


def loo_error(make, k, p, X):
    """Validation croisée « leave-one-out » sur l'entraînement, sans toucher aux points de test.
    Les deux extrémités sont exclues : les retirer demanderait d'extrapoler."""
    errs = []
    for i in range(1, len(p) - 1):
        m = np.arange(len(p)) != i
        mm = Metamodel(make(), k).fit(p[m], X[:, m])
        errs.append(relative_error(X[:, [i]], mm.predict([p[i]]))[0])
    return np.mean(errs)


# Temps de calcul de référence : durée moyenne d'une simulation LBM (sans les écritures)
sim_times = [float(t) for t in regex.findall(r"time=([\d.]+) s", open("data/sweep.log").read())]
t_sim = np.mean(sim_times) if sim_times else np.nan

summary = []
for name, label in [("mean", "champ moyen"), ("rms", "champ RMS")]:
    X_tr, X_te = fields(name)
    pod = POD(X_tr)
    print(f"\n=== {label} : énergie captée par 1, 2, 3, 5 modes :",
          np.round(100 * pod.energy()[[0, 1, 2, 4]], 3))

    rows = []
    for k in K_LIST:
        proj = relative_error(X_te, pod.reconstruct(pod.project(X_te, k))).mean()  # meilleur possible
        row = [k, proj]
        for make in REGRESSORS:
            mm = Metamodel(make(), k).fit(p_tr, X_tr)
            row.append(relative_error(X_te, mm.predict(p_te)).mean())
        rows.append(row)
    rows = np.array(rows)
    names = [make().name for make in REGRESSORS]
    np.savetxt(f"results/metamodel_{name}_vs_k.csv", rows, delimiter=",", fmt="%.6g",
               header="k,projection," + ",".join(n.replace(" ", "_") for n in names), comments="")

    # Choix de k et du régresseur par validation croisée sur l'entraînement uniquement
    k_sel = pod.n_modes_for(0.999)
    print(f"k retenu (99,9 % de l'énergie) = {k_sel}")
    print(f"{'méthode':26s} {'LOO entraînement':>17s} {'erreur test moy.':>17s} {'max':>8s} "
          f"{'apprentissage':>14s} {'prédiction':>11s}")
    for make in REGRESSORS:
        loo = loo_error(make, k_sel, p_tr, X_tr)
        t0 = time.perf_counter()
        mm = Metamodel(make(), k_sel).fit(p_tr, X_tr)
        t_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(20):
            pred = mm.predict(p_te)
        t_pred = (time.perf_counter() - t0) / 20 / len(p_te)
        err = relative_error(X_te, pred)
        print(f"{mm.regressor.name:26s} {100 * loo:16.3f}% {100 * err.mean():16.3f}% {100 * err.max():7.3f}% "
              f"{1e3 * t_fit:11.1f} ms {1e3 * t_pred:8.3f} ms")
        summary.append((label, mm.regressor.name, k_sel, loo, err.mean(), err.max(), t_fit, t_pred, t_sim))
        if isinstance(mm.regressor, GaussianProcess):
            t_pred_gp = t_pred

    # b1 / b2 : erreur en fonction de k
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.semilogy(rows[:, 0], 100 * rows[:, 1], "k--", label="projection (meilleur possible)")
    for j, n in enumerate(names):
        ax.semilogy(rows[:, 0], 100 * rows[:, 2 + j], "o-", ms=3, label=n)
    ax.set(xlabel="nombre de modes POD k", ylabel="erreur relative L2 sur le test (%)",
           title=f"{label} : erreur sur les 5 Re de test")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"figures/b_{name}_erreur_vs_k.png", dpi=150)

    # Coefficients POD en fonction de Re, avec l'incertitude du processus gaussien
    A_tr, A_te = pod.project(X_tr, 3), pod.project(X_te, 3)
    gp = GaussianProcess().fit(p_tr, A_tr.T)
    pp = np.linspace(60, 150, 200)
    Ap, sp = gp.predict(pp, return_std=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    for i, a in enumerate(axes):
        a.fill_between(pp, Ap[:, i] - 2 * sp[:, i], Ap[:, i] + 2 * sp[:, i], alpha=0.25,
                       label="processus gaussien, 2 écarts-types")
        a.plot(pp, Ap[:, i], lw=1)
        a.plot(p_tr, A_tr[i], "ko", ms=4, label="entraînement")
        a.plot(p_te, A_te[i], "rs", ms=5, mfc="none", label="test (projection)")
        a.set(xlabel="Re", title=f"coefficient a{i + 1}")
    axes[0].legend(fontsize=7)
    fig.suptitle(label, fontsize=10)
    fig.tight_layout()
    fig.savefig(f"figures/b_{name}_coefficients.png", dpi=150)

    # Comparaison des champs au Re de test le plus éloigné des points d'entraînement
    j = int(np.where(p_te == 125)[0][0]) if 125 in p_te else 0
    mm = Metamodel(GaussianProcess(), k_sel).fit(p_tr, X_tr)
    pred = mm.predict([p_te[j]])[:, 0]
    truth = X_te[:, j]
    lim = np.percentile(np.abs(truth), 99)
    kw = dict(origin="lower", cmap="RdBu_r" if name == "mean" else "magma")
    fig, axes = plt.subplots(3, 1, figsize=(7, 6.5))
    vmin = -lim if name == "mean" else 0
    axes[0].imshow(to_image(truth), vmin=vmin, vmax=lim, **kw)
    axes[0].set_title(f"{label}, simulation LBM à Re = {p_te[j]:.0f} ({t_sim:.0f} s)", fontsize=10)
    axes[1].imshow(to_image(pred), vmin=vmin, vmax=lim, **kw)
    axes[1].set_title(f"métamodèle POD ({k_sel} modes) + processus gaussien ({1e3 * t_pred_gp:.1f} ms)",
                      fontsize=10)
    err_img = to_image(pred - truth)
    el = np.nanmax(np.abs(err_img))
    axes[2].imshow(err_img, vmin=-el, vmax=el, origin="lower", cmap="RdBu_r")
    axes[2].set_title(f"écart (erreur relative L2 = {100 * relative_error(truth[:, None], pred[:, None])[0]:.2f} %,"
                      f" échelle {el / lim:.0%} de la précédente)", fontsize=10)
    for a in axes:
        a.set_xticks([]), a.set_yticks([])
    fig.tight_layout()
    fig.savefig(f"figures/b_{name}_comparaison.png", dpi=150)

with open("results/metamodel_summary.csv", "w") as f:
    f.write("champ,methode,k,loo_train,erreur_test_moy,erreur_test_max,t_apprentissage_s,"
            "t_prediction_s,t_simulation_s\n")
    for r in summary:
        f.write(",".join(str(x) if isinstance(x, str) else f"{x:.6g}" for x in r) + "\n")
print(f"\ntemps moyen d'une simulation LBM : {t_sim:.1f} s")
