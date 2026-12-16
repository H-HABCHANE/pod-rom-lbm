"""Processus gaussien multi-fidélité (co-krigeage autorégressif de Kennedy et O'Hagan, 2000) pour
une grandeur scalaire, et valeur de l'information par unité de coût.

Deux fidélités : 0 = basse (maillage grossier), 1 = haute (maillage fin).
    q_H(x) = rho * q_L(x) + delta(x),   q_L ~ GP(0, k_L),   delta ~ GP(0, k_D) indépendants.
Covariances : k_LL = k_L ; k_LH = rho k_L ; k_HH = rho^2 k_L + k_D. Toutes les observations, des
deux fidélités, forment un seul processus gaussien : la mise à jour après une simulation pas encore
lancée, de l'une ou l'autre fidélité, est la même formule que dans active.py.

Avec mf=False, le modèle n'a qu'une fidélité (haute) et un seul noyau : c'est la référence.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from active import _GH_W, _GH_X, bayes_risk


def _rbf(x1, x2, amp, ls):
    return amp * np.exp(-0.5 * (x1[:, None] - x2[None, :]) ** 2 / ls**2)


class MFGP:
    """x : (n,) paramètres, f : (n,) fidélités (0 ou 1), y : (n,) valeurs observées."""

    def __init__(self, mf=True, restarts=6, seed=0):
        self.mf, self.restarts, self.rng = mf, restarts, np.random.default_rng(seed)

    # ---- hyperparamètres : log aL, log lL, log aD, log lD, rho, log nL, log nH, log cD ----
    # cD : variance d'un terme constant dans delta (décalage inconnu entre fidélités, ou moyenne
    # inconnue en mono-fidélité) ; sans lui, le décalage est pris pour une variation rapide.
    def _unpack(self, th):
        aL, lL, aD, lD = np.exp(th[:4])
        rho = th[4]
        nL, nH, cD = np.exp(th[5:8])
        if not self.mf:
            aL, rho, nL = 0.0, 0.0, 1.0
        return aL, lL, aD, lD, rho, nL, nH, cD

    def _k(self, x1, f1, x2, f2, th=None):
        aL, lL, aD, lD, rho, _, _, cD = self._unpack(self.th if th is None else th)
        kL, kD = _rbf(x1, x2, aL, lL), _rbf(x1, x2, aD, lD) + cD
        s1 = np.where(f1 == 1, rho, 1.0)[:, None]
        s2 = np.where(f2 == 1, rho, 1.0)[None, :]
        both_h = (f1[:, None] == 1) & (f2[None, :] == 1)
        return s1 * s2 * kL + both_h * kD

    def _noise(self, f, th=None):
        _, _, _, _, _, nL, nH, _ = self._unpack(self.th if th is None else th)
        return np.where(f == 1, nH, nL)

    def _nll(self, th):
        K = self._k(self.z, self.f, self.z, self.f, th) + np.diag(self._noise(self.f, th) + 1e-10)
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        a = cho_solve(c, self.yn)
        return 0.5 * self.yn @ a + np.log(np.diag(c[0])).sum()

    def fit(self, x, f, y, th_init=None):
        self.x, self.f, self.y = np.asarray(x, float), np.asarray(f, int), np.asarray(y, float)
        self.mx, self.sx = 105.0, 26.0                     # Re standardisé (plage 60-150)
        self.my, self.sy = self.y.mean(), self.y.std() + 1e-30
        self.z, self.yn = (self.x - self.mx) / self.sx, (self.y - self.my) / self.sy
        # Simulations déterministes : le « bruit » n'est qu'une petite pépite numérique (<= 1e-5 en
        # unités standardisées) ; plus grand, il expliquerait à tort les écarts entre fidélités.
        lo = [np.log(1e-3), np.log(0.1), np.log(1e-6), np.log(0.1), -3.0, np.log(1e-10), np.log(1e-10), np.log(1e-6)]
        hi = [np.log(10.0), np.log(10.0), np.log(10.0), np.log(10.0), 3.0, np.log(1e-5), np.log(1e-5), np.log(10.0)]
        # Départs : rho estimé par régression des valeurs hautes sur les basses interpolées, plusieurs
        # corrections delta lisses, puis des départs aléatoires (la vraisemblance a plusieurs minima).
        rho0 = 1.0
        L, H = self.f == 0, self.f == 1
        if self.mf and L.sum() >= 2 and H.sum() >= 2:
            o = np.argsort(self.z[L])
            yl = np.interp(self.z[H], self.z[L][o], self.yn[L][o])
            A = np.c_[yl, np.ones(H.sum())]
            rho0 = float(np.clip(np.linalg.lstsq(A, self.yn[H], rcond=None)[0][0], -2.9, 2.9))
        starts = [np.array([0.0, 0.0, np.log(aD), np.log(lD), rho0, np.log(1e-8), np.log(1e-8), np.log(0.1)])
                  for aD in (0.01, 0.1, 0.5) for lD in (0.5, 1.5, 4.0)]
        starts += [self.rng.uniform(lo, hi) for _ in range(self.restarts)]
        if th_init is not None:            # démarrage à chaud : hyperparamètres de l'étape précédente
            starts = [np.clip(th_init, lo, hi)] + starts[::3]
        best = None
        for th0 in starts:
            res = minimize(self._nll, th0, method="L-BFGS-B", bounds=list(zip(lo, hi)))
            if best is None or res.fun < best.fun:
                best = res
        self.th = best.x
        K = self._k(self.z, self.f, self.z, self.f) + np.diag(self._noise(self.f) + 1e-10)
        self.c = cho_factor(K, lower=True)
        self.alpha = cho_solve(self.c, self.yn)
        return self

    @property
    def rho(self):
        return self._unpack(self.th)[4]

    def _post_cov(self, x1, f1, x2, f2):
        z1, z2 = (np.atleast_1d(x1) - self.mx) / self.sx, (np.atleast_1d(x2) - self.mx) / self.sx
        f1, f2 = np.broadcast_to(f1, z1.shape), np.broadcast_to(f2, z2.shape)
        k12 = self._k(z1, f1, z2, f2)
        a, b = self._k(self.z, self.f, z1, f1), self._k(self.z, self.f, z2, f2)
        return k12 - a.T @ cho_solve(self.c, b)

    def predict(self, x, fid=1):
        """Moyenne et écart-type de q à la fidélité fid (sans le bruit d'observation)."""
        z = (np.atleast_1d(x) - self.mx) / self.sx
        fz = np.full(z.shape, fid)
        ks = self._k(self.z, self.f, z, fz)
        mu = ks.T @ self.alpha
        var = np.diag(self._post_cov(x, fid, x, fid))
        return mu * self.sy + self.my, np.sqrt(np.clip(var, 1e-30, None)) * self.sy

    def value_of_information(self, cand_x, cand_f, decision_points, s):
        """Baisse attendue du risque bayésien (décisions sur q_H) si l'on observe (x, f)."""
        mu, sd = self.predict(decision_points, 1)
        r0 = bayes_risk(mu, sd, s).sum()
        out = []
        for x, f in zip(np.atleast_1d(cand_x), np.atleast_1d(cand_f)):
            c_dx = self._post_cov(decision_points, 1, [x], f)[:, 0]
            c_xx = self._post_cov([x], f, [x], f)[0, 0] + self._noise(np.array([f]))[0] + 1e-10
            st = np.sqrt(np.clip(c_dx**2 / c_xx, 0, None)) * self.sy
            sd_new = np.sqrt(np.clip(sd**2 - st**2, 1e-30, None))
            r = sum(w * bayes_risk(mu + xq * st, sd_new, s) for xq, w in zip(_GH_X, _GH_W))
            out.append(r0 - r.sum())
        return np.array(out)
