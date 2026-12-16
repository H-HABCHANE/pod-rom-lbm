"""Apprentissage actif orienté décision sur le métamodèle POD + processus gaussien.

Question : avec un budget de simulations limité, quelles simulations lancer ? Celles qui rendent
le champ prédit le plus précis ne sont pas forcément celles qui améliorent le plus une décision
prise à partir de ce champ.

Décision étudiée : pour chaque point de fonctionnement Re, autoriser ou non le fonctionnement selon
qu'une grandeur de capteur q(Re) (fluctuation moyenne de vorticité dans une zone du sillage) dépasse
un seuil s. Coûts asymétriques : autoriser à tort coûte C_FA, interdire à tort coûte C_FF.

q est une fonction linéaire du champ, donc des coefficients POD : q = w.(m + Phi a). Avec un processus
gaussien indépendant par coefficient, q est gaussien de moyenne w.m + sum_j (w.phi_j) mu_j et de
variance sum_j (w.phi_j)^2 sigma_j^2, à laquelle s'ajoute une variance d'erreur de troncature POD
estimée par validation croisée (sans elle, l'incertitude est très sous-estimée : voir README).
Une nouvelle simulation réduit la partie « processus gaussien », pas la partie troncature.
"""

import numpy as np
from scipy.linalg import cho_solve
from scipy.special import ndtr

from pod import POD, GaussianProcess

C_FA = 10.0  # autoriser alors que q > s (risque pour la structure)
C_FF = 1.0   # interdire alors que q <= s (production perdue)

_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(32)  # quadrature de Gauss-Hermite (loi normale)
_GH_W = _GH_W / _GH_W.sum()


def _phi(z):
    return ndtr(z)


def bayes_risk(mu, sd, s, c_fa=C_FA, c_ff=C_FF):
    """Risque de la meilleure action quand q ~ N(mu, sd^2) : min(C_FA P(q>s), C_FF P(q<=s))."""
    p_over = 1.0 - _phi((s - mu) / np.maximum(sd, 1e-300))
    return np.minimum(c_fa * p_over, c_ff * (1.0 - p_over))


def bayes_action(mu, sd, s, c_fa=C_FA, c_ff=C_FF):
    """True = autoriser. On autorise si le coût attendu d'autoriser est le plus faible."""
    p_over = 1.0 - _phi((s - mu) / np.maximum(sd, 1e-300))
    return c_fa * p_over < c_ff * (1.0 - p_over)


def realized_cost(allow, q_true, s, c_fa=C_FA, c_ff=C_FF):
    """Coût réel des décisions, connaissant la vraie valeur de q."""
    return np.where(allow, c_fa * (q_true > s), c_ff * (q_true <= s))


class QoIModel:
    """POD des champs simulés, un processus gaussien par coefficient, et la grandeur q = w.champ.

    X : (n_points, n) champs simulés ; w : (n_points,) poids du capteur ; energy : énergie POD gardée.
    """

    def __init__(self, p, X, w, energy=0.999, k_max=None, model_error=True):
        self.p = np.asarray(p, float)
        self.pod = POD(X)
        k = self.pod.n_modes_for(energy)
        self.k = max(1, min(k, X.shape[1] - 1, k_max or k))
        A = self.pod.project(X, self.k)                       # (k, n)
        self.gp = GaussianProcess().fit(self.p, A.T)
        self.w = w
        self.q_obs = w @ X                                    # q est connu exactement là où l'on a simulé
        self.wm = float(w @ self.pod.mean[:, 0])
        self.wphi = w @ self.pod.modes[:, :self.k]            # (k,)
        # variance du terme de bruit (WhiteKernel) de chaque processus gaussien, en unités standardisées
        self._noise = np.array([gp.kernel_.k2.noise_level for gp in self.gp.gps])
        # Erreur de troncature POD sur q, que le processus gaussien ignore : estimée sans regarder
        # de nouvelle simulation, en projetant chaque champ simulé sur la base POD des autres
        # (validation croisée leave-one-out), avec le même nombre de modes.
        self.trunc_var = 0.0
        if model_error and X.shape[1] > self.k + 1:
            r = []
            for i in range(X.shape[1]):
                pod_i = POD(np.delete(X, i, axis=1))
                xi = X[:, [i]]
                r.append(float(w @ (xi - pod_i.reconstruct(pod_i.project(xi, self.k)))[:, 0]))
            self.trunc_var = float(np.mean(np.square(r)))

    def coeffs(self, p):
        return self.gp.predict(np.atleast_1d(p), return_std=True)  # (n_p, k) chacun

    def field(self, p):
        A, _ = self.coeffs(p)
        return self.pod.reconstruct(A.T)

    def field_var(self, p):
        """Variance totale prédite du champ (modes orthonormés) : sum_j sigma_j^2."""
        _, S = self.coeffs(p)
        return (S**2).sum(axis=1)

    def qoi(self, p):
        A, S = self.coeffs(p)
        mu = self.wm + A @ self.wphi
        sd = np.sqrt((S**2) @ self.wphi**2 + self.trunc_var)
        p = np.atleast_1d(np.asarray(p, float))
        for i, pi in enumerate(self.p):
            hit = np.isclose(p, pi)
            mu[hit], sd[hit] = self.q_obs[i], 0.0
        return mu, sd

    # ---- noyaux a posteriori, pour simuler l'effet d'une simulation pas encore lancée ----
    def _post_cov(self, x1, x2):
        """Covariance a posteriori de chaque coefficient standardisé entre x1 et x2 : (k, n1, n2)."""
        z1 = self.gp.scaler_p.transform(np.atleast_1d(x1)[:, None])
        z2 = self.gp.scaler_p.transform(np.atleast_1d(x2)[:, None])
        out = []
        for gp in self.gp.gps:
            K = gp.kernel_
            k12 = K(z1, z2)
            Kt1, Kt2 = K(gp.X_train_, z1), K(gp.X_train_, z2)
            # L L^T = K(X, X) + bruit, stocké par scikit-learn
            v = cho_solve((gp.L_, True), Kt2)
            out.append(k12 - Kt1.T @ v)
        return np.stack(out)

    def value_of_information(self, candidates, decision_points, s, noise=1e-12):
        """Baisse attendue du risque bayésien total sur decision_points si l'on simule en x.

        Une simulation en x observe tous les coefficients ; à hyperparamètres fixés, la moyenne a
        posteriori de q en x' se déplace d'une gaussienne centrée de variance
        st^2(x') = sum_j (w.phi_j)^2 a_std_j^2 c_j(x', x)^2 / c_j(x, x)
        et la variance de q en x' baisse d'autant. On intègre le risque sur ce déplacement ; en x
        lui-même, q devient connu exactement et le risque s'annule.
        """
        mu, sd = self.qoi(decision_points)
        r0 = bayes_risk(mu, sd, s).sum()
        scale2 = (self.wphi * self.gp.a_std) ** 2                       # (k,)
        voi = []
        for x in np.atleast_1d(candidates):
            c_dx = self._post_cov(decision_points, [x])[:, :, 0]        # (k, nd)
            c_xx = self._post_cov([x], [x])[:, 0, 0] + self._noise + noise  # (k,)
            st2 = (scale2[:, None] * c_dx**2 / c_xx[:, None]).sum(axis=0)
            st = np.sqrt(np.clip(st2, 0, None))
            sd_new = np.sqrt(np.clip(sd**2 - st2, 1e-30, None))
            r = sum(wq * bayes_risk(mu + xq * st, sd_new, s) for xq, wq in zip(_GH_X, _GH_W))
            r[np.isclose(decision_points, x)] = 0.0             # simulé : q y devient connu exactement
            voi.append(r0 - r.sum())
        return np.array(voi)


# ---------- Stratégies d'acquisition : renvoient l'indice du candidat choisi ----------

def pick_random(model, cand, dec, s, rng):
    return int(rng.integers(len(cand)))


def pick_space_filling(model, cand, dec, s, rng):
    """Le candidat le plus éloigné des simulations déjà faites (maximin)."""
    d = np.abs(cand[:, None] - model.p[None, :]).min(axis=1)
    return int(np.argmax(d))


def pick_field_variance(model, cand, dec, s, rng):
    """Orientée précision : là où l'incertitude sur le champ entier est la plus grande."""
    return int(np.argmax(model.field_var(cand)))


def pick_u_function(model, cand, dec, s, rng):
    """Orientée seuil (Echard et al. 2011, AK-MCS) : min |mu - s| / sigma, le point le plus
    susceptible d'être du mauvais côté du seuil."""
    mu, sd = model.qoi(cand)
    return int(np.argmin(np.abs(mu - s) / np.maximum(sd, 1e-300)))


def pick_voi(model, cand, dec, s, rng):
    """Orientée décision : plus grande baisse attendue du risque bayésien."""
    return int(np.argmax(model.value_of_information(cand, dec, s)))


STRATEGIES = {
    "hasard": pick_random,
    "remplissage (maximin)": pick_space_filling,
    "incertitude sur le champ": pick_field_variance,
    "fonction U (seuil)": pick_u_function,
    "valeur de l'information": pick_voi,
}
