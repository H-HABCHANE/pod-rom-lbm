"""Partie E : flux de chaleur retrouvé à partir de 12 thermocouples, avec un modèle réduit d'un calcul 3D.

python thermique_inverse.py complet     # réponses du modèle complet (13 calculs, environ 15 min sur 3 coeurs)
python thermique_inverse.py mesures     # 46 essais virtuels, maillage plus fin que celui de l'inversion
python thermique_inverse.py reduit      # base POD, erreurs du modèle réduit
python thermique_inverse.py inverse     # réglage (essais 100 à 105) puis --final (essais 0 à 39)

Chaque essai virtuel comporte deux enregistrements sur la même paroi : une caractérisation à flux connu et uniforme,
puis le chauffage inconnu, avec un autre coefficient d'échange h.
"""

import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from inverse import (BORNES, BRUIT, CAPTEURS, DT, DUREE, NOEUDS_T, PAS_MESURE, Solveur, charges, flux_reel, grille,
                     grille_locale, identifie, loi_a_priori, matrice_G, observateur)
from thermique import L, Paroi, Reduit, base_pod, gradient_conjugue

DONNEES, RES = Path("data/thermique"), Path("results")
APPRENTISSAGE = [(k, h) for k in (0.21, 0.30, 0.39) for h in (12.0, 30.0, 58.0)]
VALIDATION = [(0.25, 20.0), (0.34, 45.0), (0.37, 16.0)]
HORS_DOMAINE = [(0.60, 120.0)]
RANGS = [10, 25, 50, 100, 150, 200]
REGLAGE, FINAL = range(100, 106), range(40)
RAF_VERITE, DT_VERITE = 1.5, 0.5
FLUX_CONNU = 2.0e4  # W/m2, uniforme et constant pendant la caractérisation


def nom(theta):
    return DONNEES / f"complet_{theta[0]:.2f}_{theta[1]:.0f}.npz"


def calcul_complet(theta):
    if nom(theta).exists():
        return
    p = Paroi()
    C, t0 = p.mesure(CAPTEURS), time.perf_counter()
    X = []

    def sortie(T):
        sortie.n += 1
        if sortie.n % 5 == 0:
            X.append(T.astype(np.float32))
        return C @ T

    sortie.n = 0
    rep = p.simule(*theta, charges(p.F), DT, sortie)
    duree = time.perf_counter() - t0
    X = np.concatenate(X, 1).astype(float)
    if theta in APPRENTISSAGE:  # compression : 250 modes pondérés suffisent à la base commune
        V, s = base_pod(p.M, X, 250)
        X = V * s[: V.shape[1]]
    np.savez(nom(theta), rep=rep, X=X.astype(np.float32), duree=duree)
    print(theta, f"{duree:.0f} s", flush=True)


def mesure_virtuelle(graine):
    f = DONNEES / f"essai_{graine}.npz"
    if f.exists():
        return
    rng = np.random.default_rng(graine)
    theta = [rng.uniform(*BORNES["kp"]), rng.uniform(*BORNES["h"])]
    q, p = flux_reel(rng), Paroi(RAF_VERITE)
    C, x, y = p.mesure(CAPTEURS), p.P[:, 0], p.P[:, 1]
    t = np.arange(1, int(DUREE / DT_VERITE) + 1) * DT_VERITE
    T = p.simule(*theta, (p.S @ q(x, y, s) for s in t), DT_VERITE, lambda T: C @ T, gradient_conjugue)
    garde = int(PAS_MESURE / DT_VERITE)
    exact = T[garde - 1:: garde].ravel()
    np.savez(f, theta=theta, exact=exact, y=exact + BRUIT * rng.standard_normal(len(exact)))
    print("essai", graine, flush=True)


def caracterisation_virtuelle(graine):
    f = DONNEES / f"caract_{graine}.npz"
    if f.exists():
        return
    rng = np.random.default_rng(10_000 + graine)
    theta = [float(np.load(DONNEES / f"essai_{graine}.npz")["theta"][0]), rng.uniform(*BORNES["h"])]
    p = Paroi(RAF_VERITE)
    C, b = p.mesure(CAPTEURS), p.F.sum(1) * FLUX_CONNU
    T = p.simule(*theta, [b] * int(DUREE / DT_VERITE), DT_VERITE, lambda T: C @ T, gradient_conjugue)
    garde = int(PAS_MESURE / DT_VERITE)
    exact = T[garde - 1:: garde].ravel()
    np.savez(f, theta=theta, y=exact + BRUIT * rng.standard_normal(len(exact)))
    print("caractérisation", graine, flush=True)


def base_reduite():
    f = DONNEES / "reduit.npz"
    p = Paroi()
    if not f.exists():
        X = np.concatenate([np.load(nom(t))["X"].astype(float) for t in APPRENTISSAGE], 1)
        V, s = base_pod(p.M, X, max(RANGS))
        np.savez(f, V=V, s=s)
    d = np.load(f)
    return p, d["V"], d["s"]


def G_reduit(m, C, theta):
    Cr = C @ m.V
    return matrice_G(m.simule(*theta, charges(m.F), DT, lambda a: Cr @ a))


def etape_reduit():
    p, V, s = base_reduite()
    C, rom = p.mesure(CAPTEURS), Reduit(p, V)
    m0, P0 = loi_a_priori()
    LP = np.linalg.cholesky(P0)
    lignes = []
    for theta in APPRENTISSAGE + VALIDATION + HORS_DOMAINE:
        d = np.load(nom(theta))
        G = matrice_G(d["rep"])
        cas = "apprentissage" if theta in APPRENTISSAGE else "validation" if theta in VALIDATION else "hors domaine"
        for r in RANGS:
            t0 = time.perf_counter()
            m = rom.tronque(r)
            E = G_reduit(m, C, theta) - G
            duree = time.perf_counter() - t0
            # écart-type de l'erreur aux capteurs pour un flux tiré dans l'a priori
            e = np.sqrt(((E @ m0) ** 2 + ((E @ LP) ** 2).sum(1)))
            champ = ""
            if theta not in APPRENTISSAGE:
                X = d["X"].astype(float)
                Y = m.V @ np.concatenate(m.simule(*theta, charges(m.F), DT)[4::5], 1)
                champ = np.sqrt(((Y - X) * (p.M @ (Y - X))).sum() / (X * (p.M @ X)).sum())
            lignes.append([cas, *theta, r, np.sqrt((e**2).mean()), e.max(), champ, duree, float(d["duree"])])
            print(*[f"{v:.4g}" if isinstance(v, float) else v for v in lignes[-1]], flush=True)
    ecrit("thermique_reduit.csv", ["cas", "kp", "h", "modes", "erreur_capteurs_K", "erreur_max_K", "erreur_champ",
                                   "temps_reduit_s", "temps_complet_s"], lignes)


def ecrit(fichier, entete, lignes):
    with open(RES / fichier, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(entete)
        w.writerows([[f"{v:.5g}" if isinstance(v, (float, np.floating)) else v for v in li] for li in lignes])


def covariance_erreur(rom, C, r):
    """Erreur aux capteurs du modèle à r modes, estimée contre le plus grand : aucun calcul complet de plus.

    Moyenne sur les 9 points d'apprentissage et sur les flux de l'a priori ; puis idem pour le flux connu.
    """
    m0, P0 = loi_a_priori()
    LP, S, U = np.linalg.cholesky(P0), 0, 0
    for t in APPRENTISSAGE:
        E = G_reduit(rom.tronque(r), C, t) - G_reduit(rom, C, t)
        A, u = np.column_stack([E @ m0, E @ LP]), E @ np.full(len(m0), FLUX_CONNU)
        S, U = S + A @ A.T, U + np.outer(u, u)
    return S / len(APPRENTISSAGE), U / len(APPRENTISSAGE)


PTS = np.stack(np.meshgrid(*[np.linspace(0.1, 0.9, 9) * L] * 2, indexing="ij"), -1).reshape(-1, 2)
INSTANTS = np.arange(5.0, 116.0, 10.0)
LIBRE, MILIEU = "sans caractérisation, kp et h libres", "sans caractérisation, kp et h supposés au milieu"
RESULTATS = ["erreur_flux", "erreur_flux_moyen", "couverture_90", "ecart_type_relatif", "erreur_kp", "kp_couvert",
             "temps_s"]


def reponse_connue(m, C):
    Cr, b = C @ m.V, m.F.sum(1) * FLUX_CONNU
    n = int(PAS_MESURE / DT)
    return lambda t: m.simule(*t, [b] * int(DUREE / DT), DT, lambda a: Cr @ a)[n - 1:: n].ravel()


def vrai_flux(graine):
    rng = np.random.default_rng(graine)
    rng.uniform(size=2)  # mêmes tirages que mesure_virtuelle
    return flux_reel(rng)


def note(sol, y, vrai, kp_vrai, t0):
    mu, sd, th, sth, _ = sol.predit(y, observateur(PTS, INSTANTS))
    duree = time.perf_counter() - t0
    M, Vr = (v.reshape(len(INSTANTS), -1).mean(1) for v in (mu, vrai))
    return [np.linalg.norm(mu - vrai) / np.linalg.norm(vrai), np.abs(M / Vr - 1).mean(),
            (np.abs(mu - vrai) < 1.645 * sd).mean(), sd.mean() / vrai.mean(), th[0] / kp_vrai - 1,
            float(abs(th[0] - kp_vrai) < 1.645 * sth[0]), duree]


def solveur_caracterise(m, C, y_caract, covs=(None, None)):
    """Étape 1 : kp par l'essai à flux connu. Étape 2 : solveur du flux, h de nouveau inconnu."""
    est, cov = identifie(reponse_connue(m, C), y_caract, covs[1])
    th, lp = grille_locale(est[0], np.sqrt(cov[0, 0]))
    return Solveur(th, [G_reduit(m, C, t) for t in th], covs[0], lp)


def traite(travail):
    methode, r, corrige, graines = travail
    p, V, _ = base_reduite()
    C, rom, res = p.mesure(CAPTEURS), Reduit(p, V), []
    m = rom.tronque(r)
    covs = covariance_erreur(rom, C, r) if corrige else (None, None)
    if methode in (LIBRE, MILIEU):
        th = grille() if methode == LIBRE else np.array([[0.30, 35.0]])
        commun = Solveur(th, [G_reduit(m, C, t) for t in th])
    for g in graines:
        e, c = np.load(DONNEES / f"essai_{g}.npz"), np.load(DONNEES / f"caract_{g}.npz")
        q, t0 = vrai_flux(g), time.perf_counter()
        vrai = np.concatenate([q(PTS[:, 0], PTS[:, 1], t) for t in INSTANTS])
        sol = commun if methode in (LIBRE, MILIEU) else solveur_caracterise(m, C, c["y"], covs)
        res.append([methode, r, int(corrige), g, *note(sol, e["y"], vrai, e["theta"][0], t0)])
    return res


def etape_inverse(graines, fichier):
    cas = [("caractérisation puis flux", r, c) for r in RANGS for c in (False, True) if not (c and r == max(RANGS))]
    cas += [(LIBRE, max(RANGS), False), (MILIEU, max(RANGS), False)]
    lots = [list(graines)[i::3] for i in range(3)]
    with ProcessPoolExecutor(3) as ex:
        lignes = sum(ex.map(traite, [(*c, lot) for c in cas for lot in lots]), [])
    ecrit(fichier, ["methode", "modes", "erreur_modele_prise_en_compte", "essai", *RESULTATS], lignes)
    print("| Méthode | Modes | Erreur du modèle | Flux | Flux moyen | Couverture à 90 % | kp | kp couvert |")
    print("|---|---|---|---|---|---|---|---|")
    for c in cas:
        a = np.abs(np.array([li[4:] for li in lignes if li[:3] == [c[0], c[1], int(c[2])]]))
        v = a.mean(0) * 100
        print(f"| {c[0]} | {c[1]} | {'prise en compte' if c[2] else 'ignorée'} | {v[0]:.1f} % | {v[1]:.1f} % | "
              f"{v[2]:.0f} % (pire {100 * a[:, 2].min():.0f} %) | {v[4]:.1f} % | {v[5]:.0f} % | {a[:, 6].mean():.1f} s")


if __name__ == "__main__":
    DONNEES.mkdir(parents=True, exist_ok=True)
    etape = sys.argv[1]
    if etape in ("complet", "mesures"):
        with ProcessPoolExecutor(3) as ex:
            if etape == "complet":
                list(ex.map(calcul_complet, APPRENTISSAGE + VALIDATION + HORS_DOMAINE))
            else:
                list(ex.map(mesure_virtuelle, [*REGLAGE, *FINAL]))
                list(ex.map(caracterisation_virtuelle, [*REGLAGE, *FINAL]))
    elif etape == "reduit":
        etape_reduit()
    elif "--final" in sys.argv:
        etape_inverse(FINAL, "thermique_inverse.csv")
    else:
        etape_inverse(REGLAGE, "thermique_reglage.csv")
