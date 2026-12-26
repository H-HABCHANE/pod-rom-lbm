"""Problème inverse thermique : flux reçu q(x, y, t) et paramètres (kp, h) à partir de thermocouples bruités.

Pour (kp, h) fixés, la mesure est linéaire en flux : y = G(kp, h) a + bruit. Avec un a priori gaussien sur a,
la loi a posteriori du flux est gaussienne et exacte. (kp, h) est intégré sur une grille, chaque point étant
pondéré par sa vraisemblance marginale. Cette grille demande beaucoup de calculs : d'où le modèle réduit.

kp et le début du chauffage se compensent presque : kp est donc identifié d'abord par un essai à flux connu
(identifie), puis utilisé avec son incertitude pour chercher le flux.
"""

import numpy as np

from thermique import L, NOEUDS_FLUX, chapeaux, formes_flux

DUREE, DT, PAS_MESURE = 120.0, 1.0, 2.0
NOEUDS_T = np.arange(0.0, DUREE + 1, 10.0)
BRUIT = 0.5  # K
CAPTEURS = np.array([[x, y] for x in (0.015, 0.05, 0.085) for y in (0.015, 0.035, 0.065, 0.085)])  # face froide
BORNES = {"kp": (0.20, 0.40), "h": (10.0, 60.0)}
FLUX_MOYEN, ET_COMMUN, ET_LOCAL, LONG_T, LONG_X = 2.5e4, 1.5e4, 1.0e4, 25.0, 0.03  # a priori


def charges(F):
    """Réponses utiles : demi-chapeau en t = 0, puis chapeau centré sur t = 10 s, pour chaque point de contrôle."""
    phi = chapeaux(np.arange(1, int(DUREE / DT) + 1) * DT, NOEUDS_T)[:, :2]
    return (np.concatenate([F * a, F * b], 1) for a, b in phi)


def matrice_G(reponses):
    """reponses (pas, capteurs, 2 nf) -> G (mesures, nt nf). Les chapeaux suivants sont des décalages du deuxième."""
    pas, nc, nf = reponses.shape[0], reponses.shape[1], reponses.shape[2] // 2
    decal, garde = int(round(NOEUDS_T[1] / DT)), int(round(PAS_MESURE / DT))
    G = np.zeros((pas, nc, len(NOEUDS_T), nf))
    G[:, :, 0] = reponses[:, :, :nf]
    for j in range(1, len(NOEUDS_T)):
        d = (j - 1) * decal
        G[d:, :, j] = reponses[: pas - d, :, nf:]
    return G[garde - 1:: garde].reshape(-1, len(NOEUDS_T) * nf)


def loi_a_priori():
    def cor(a, b, long):
        return np.exp(-0.5 * ((a[:, None] - b[None, :]) / long) ** 2)

    x = np.repeat(NOEUDS_FLUX, len(NOEUDS_FLUX))
    y = np.tile(NOEUDS_FLUX, len(NOEUDS_FLUX))
    espace = ET_COMMUN**2 + ET_LOCAL**2 * cor(x, x, LONG_X) * cor(y, y, LONG_X)
    n = len(NOEUDS_T) * len(x)
    return np.full(n, FLUX_MOYEN), np.kron(cor(NOEUDS_T, NOEUDS_T, LONG_T), espace) + 1e-6 * ET_LOCAL**2 * np.eye(n)


def observateur(pts, t):
    """Flux aux points pts et aux instants t à partir des coefficients : (len(t) len(pts), nt nf)."""
    return np.kron(chapeaux(t, NOEUDS_T), formes_flux(pts[:, 0], pts[:, 1]))


class Solveur:
    """Prépare une fois la grille (kp, h) ; chaque jeu de mesures est ensuite traité en une fraction de seconde.

    erreur_modele : covariance (mesures x mesures) de l'erreur du modèle réduit, ajoutée au bruit.
    """

    def __init__(self, thetas, Gs, erreur_modele=None, log_prior=0.0):
        self.thetas, self.Gs, self.log_prior = np.asarray(thetas), Gs, log_prior
        self.m0, P0 = loi_a_priori()
        n = Gs[0].shape[0]
        R = BRUIT**2 * np.eye(n) + (0 if erreur_modele is None else erreur_modele)
        self.W = np.linalg.inv(np.linalg.cholesky(R))  # blanchiment du bruit
        self.logdetR = -2 * np.log(np.diag(self.W)).sum()
        self.LP = np.linalg.cholesky(P0)
        self.pre = []
        for G in Gs:
            A = self.W @ G @ self.LP
            C = np.linalg.cholesky(np.eye(A.shape[1]) + A.T @ A)
            self.pre.append((A, C, self.logdetR + 2 * np.log(np.diag(C)).sum()))

    def resout(self, y):
        """Poids de chaque (kp, h), moyennes et facteurs de covariance du flux."""
        logp, moyennes = [], []
        for G, (A, C, logdet) in zip(self.Gs, self.pre):
            r = self.W @ (y - G @ self.m0)
            z = np.linalg.solve(C, A.T @ r)
            logp.append(-0.5 * (r @ r - z @ z + logdet))
            moyennes.append(self.m0 + self.LP @ np.linalg.solve(C.T, z))
        logp = np.array(logp) + self.log_prior
        poids = np.exp(logp - logp.max())
        return poids / poids.sum(), np.array(moyennes)

    def predit(self, y, O):
        """Moyenne et écart-type a posteriori de O a, puis moyenne et écart-type de (kp, h), et poids."""
        poids, moy = self.resout(y)
        utile = np.flatnonzero(poids > 1e-6)
        m = moy @ O.T
        mu = poids @ m
        var = np.zeros(len(mu))
        for i in utile:
            B = np.linalg.solve(self.pre[i][1], (O @ self.LP).T)
            var += poids[i] * ((B**2).sum(0) + (m[i] - mu) ** 2)
        t = poids @ self.thetas
        return mu, np.sqrt(var), t, np.sqrt(poids @ (self.thetas - t) ** 2), poids


def grille(n_kp=13, n_h=11):
    return np.array([(k, h) for k in np.linspace(*BORNES["kp"], n_kp) for h in np.linspace(*BORNES["h"], n_h)])


def identifie(modele, y, erreur_modele=None, depart=(0.3, 30.0), iterations=12):
    """(kp, h) par Gauss-Newton sur un essai à flux connu ; modele(theta) -> mesures. Rend estimation et covariance."""
    W = np.linalg.inv(np.linalg.cholesky(BRUIT**2 * np.eye(len(y)) + (0 if erreur_modele is None else erreur_modele)))
    bas, haut = np.array([0.1, 1.0]), np.array([0.8, 150.0])
    u = np.log(depart)  # logarithmes : paramètres positifs
    for _ in range(iterations):
        f = modele(np.exp(u))
        J = np.column_stack([(modele(np.exp(u + e)) - f) / 1e-4 for e in 1e-4 * np.eye(2)])
        pas = np.linalg.lstsq(W @ J, W @ (y - f), rcond=None)[0]
        u = np.clip(u + np.clip(pas, -0.5, 0.5), np.log(bas), np.log(haut))
        if np.abs(pas).max() < 1e-6:
            break
    t = np.exp(u)
    return t, np.linalg.inv((W @ J).T @ (W @ J)) * np.outer(t, t)


def grille_locale(kp, et_kp, n_h=8):
    """5 valeurs de kp autour de l'estimation, h libre ; rend les points et le log de l'a priori sur kp."""
    e = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    th = np.array([(kp + a * et_kp, h) for a in e for h in np.linspace(*BORNES["h"], n_h)])
    return th, np.repeat(-0.5 * e**2, n_h)


def flux_reel(rng):
    """Flux « vrai » : montée, ondulation et tache chaude gaussienne. Il n'appartient PAS à l'espace cherché."""
    q0, t0, larg = rng.uniform(1.2e4, 3.0e4), rng.uniform(15, 50), rng.uniform(5, 12)
    amp, per, ph = rng.uniform(0, 0.3), rng.uniform(50, 100), rng.uniform(0, 2 * np.pi)
    A, s = rng.uniform(0.5, 1.5), rng.uniform(0.018, 0.030)
    xc, yc = rng.uniform(0.2 * L, 0.8 * L, 2)

    def q(x, y, t):
        temps = q0 * (0.4 + 0.6 / (1 + np.exp(-(t - t0) / larg))) * (1 + amp * np.sin(2 * np.pi * t / per + ph))
        return temps * (1 + A * np.exp(-((x - xc) ** 2 + (y - yc) ** 2) / (2 * s**2)))

    return q
