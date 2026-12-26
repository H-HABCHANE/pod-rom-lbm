"""Figures de la partie E, à partir de results/thermique_*.csv et d'un essai virtuel."""

import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from inverse import BRUIT, CAPTEURS, observateur
from thermique import L, Reduit
from thermique_inverse import DONNEES, FINAL, RANGS, base_reduite, solveur_caracterise, vrai_flux

BLEU, ORANGE, GRIS = "#2a78d6", "#eb6834", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})


def lit(nom):
    with open(f"results/{nom}.csv") as f:
        return list(csv.DictReader(f))


def figure_modes():
    d, inv = defaultdict(list), defaultdict(list)
    for li in lit("thermique_reduit"):
        d[li["cas"], int(li["modes"])].append(float(li["erreur_capteurs_K"]))
    for li in lit("thermique_inverse"):
        if li["methode"].startswith("caract"):
            inv[li["erreur_modele_prise_en_compte"], int(li["modes"])].append(100 * float(li["couverture_90"]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for cas, c in (("validation", BLEU), ("hors domaine", ORANGE)):
        a.semilogy(RANGS, [np.mean(d[cas, r]) for r in RANGS], "o-", color=c, label=cas)
    a.axhline(BRUIT, color=GRIS, ls="--", lw=1)
    a.text(RANGS[-1], BRUIT * 1.12, "bruit des thermocouples", color=GRIS, ha="right")
    a.set(xlabel="modes du modèle réduit", ylabel="erreur aux capteurs (K)", title="Erreur du modèle réduit")
    a.legend(frameon=False)
    b.plot(RANGS, [np.mean(inv["0", r]) for r in RANGS], "o-", color=ORANGE, label="erreur du modèle ignorée")
    b.plot(RANGS[:-1], [np.mean(inv["1", r]) for r in RANGS[:-1]], "o-",
           color=BLEU, label="erreur du modèle prise en compte")
    b.axhline(90, color=GRIS, ls="--", lw=1)
    b.set(xlabel="modes du modèle réduit", ylabel="flux réel dans l'intervalle à 90 % (%)", ylim=(0, 100),
          title="Fiabilité des intervalles")
    b.legend(frameon=False, loc="lower right")
    fig.savefig("figures/e1_modes.png")


def figure_essai():
    """Essai d'erreur médiane parmi les essais finaux : ni le meilleur, ni le pire."""
    r = max(RANGS)
    e = [(float(li["erreur_flux"]), int(li["essai"])) for li in lit("thermique_inverse")
         if li["methode"].startswith("caract") and int(li["modes"]) == r]
    g = sorted(e)[len(FINAL) // 2][1]
    p, V, _ = base_reduite()
    m, d, q = Reduit(p, V).tronque(r), np.load(DONNEES / f"essai_{g}.npz"), vrai_flux(g)
    sol = solveur_caracterise(m, p.mesure(CAPTEURS), np.load(DONNEES / f"caract_{g}.npz")["y"])
    s, inst = np.linspace(0, L, 41), 60.0
    X = np.stack(np.meshgrid(s, s, indexing="ij"), -1).reshape(-1, 2)
    vrai = q(X[:, 0], X[:, 1], inst) / 1e3
    mu, sd = (v / 1e3 for v in sol.predit(d["y"], observateur(X, np.array([inst])))[:2])
    pic, t = X[[np.argmax(vrai)]], np.arange(0, 121, 2.0)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True, width_ratios=(1, 1, 1.35))
    for a, v, titre in zip(ax, (vrai, mu), ("Flux réel à 60 s", "Flux retrouvé à 60 s")):
        im = a.pcolormesh(1e3 * s, 1e3 * s, v.reshape(41, 41).T, cmap="Oranges", vmin=0, vmax=max(vrai.max(), mu.max()),
                          shading="gouraud")
        a.plot(*1e3 * CAPTEURS.T, "k.", ms=5)
        a.set(title=titre, xlabel="x (mm)", ylabel="y (mm)", aspect="equal")
    fig.colorbar(im, ax=ax[:2], label="kW/m²", shrink=0.85)
    m_, s_ = (v / 1e3 for v in sol.predit(d["y"], observateur(pic, t))[:2])
    ax[2].fill_between(t, m_ - 1.645 * s_, m_ + 1.645 * s_, color=BLEU, alpha=0.2, lw=0, label="intervalle à 90 %")
    ax[2].plot(t, m_, color=BLEU, label="retrouvé")
    ax[2].plot(t, [q(*pic[0], u) / 1e3 for u in t], "k--", lw=1.2, label="réel")
    ax[2].set(title="Flux au point le plus chaud", xlabel="temps (s)", ylabel="kW/m²", ylim=(0, None))
    ax[2].legend(frameon=False, loc="lower right")
    fig.savefig("figures/e2_flux_retrouve.png")
    print("essai", g)


if __name__ == "__main__":
    figure_modes()
    figure_essai()
