"""POD (Proper Orthogonal Decomposition) par SVD et métamodèles paramétriques.

Notations : une matrice d'instantanés X de taille (n_points, n_instantanés), une colonne par champ.
  X = X_moy + Phi @ A   avec Phi (n_points, k) les modes POD et A (k, n_instantanés) les coefficients.
"""

import numpy as np
from scipy.interpolate import RBFInterpolator, interp1d
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


class POD:
    """Modes POD d'une matrice d'instantanés, calculés par SVD réduite."""

    def __init__(self, X, center=True):
        self.mean = X.mean(axis=1, keepdims=True) if center else np.zeros((X.shape[0], 1))
        U, s, _ = np.linalg.svd(X - self.mean, full_matrices=False)
        self.modes = U        # colonnes orthonormées
        self.sigma = s        # valeurs singulières, décroissantes

    def energy(self):
        """Énergie cumulée captée par les k premiers modes (k = 1, 2, ...)."""
        e = self.sigma**2
        return np.cumsum(e) / e.sum()

    def n_modes_for(self, target):
        return int(np.searchsorted(self.energy(), target) + 1)

    def project(self, X, k):
        """Coefficients des champs X sur les k premiers modes : A = Phi_k^T (X - X_moy)."""
        return self.modes[:, :k].T @ (X - self.mean)

    def reconstruct(self, A):
        k = A.shape[0]
        return self.mean + self.modes[:, :k] @ A


def relative_error(X_true, X_pred):
    """Erreur relative en norme L2 (Frobenius) de chaque colonne."""
    return np.linalg.norm(X_true - X_pred, axis=0) / np.linalg.norm(X_true, axis=0)


# ---------- Régressions paramètre -> coefficients POD ----------
# Chaque régression s'entraîne sur (p_train (n,), A_train (n, k)) et prédit A pour de nouveaux p.

class LinearInterp:
    name = "interpolation linéaire"

    def fit(self, p, A):
        self.f = interp1d(p, A, axis=0, kind="linear", fill_value="extrapolate")
        return self

    def predict(self, p):
        return self.f(p)


class Polynomial:
    def __init__(self, degree=3, alpha=1e-6):
        self.name = f"polynôme degré {degree}"
        self.model = make_pipeline(StandardScaler(), PolynomialFeatures(degree), Ridge(alpha=alpha))

    def fit(self, p, A):
        self.model.fit(p[:, None], A)
        return self

    def predict(self, p):
        return self.model.predict(p[:, None])


class RBFInterp:
    name = "interpolation RBF"

    def fit(self, p, A):
        self.scale = p.std()
        self.f = RBFInterpolator(p[:, None] / self.scale, A, kernel="thin_plate_spline")
        return self

    def predict(self, p):
        return self.f(p[:, None] / self.scale)


class GaussianProcess:
    """Processus gaussien (krigeage), un par coefficient POD : chaque coefficient a sa propre
    longueur de corrélation (les modes d'ordre élevé varient plus vite avec le paramètre).
    Donne aussi un écart-type de prédiction."""
    name = "processus gaussien"

    def fit(self, p, A):
        self.scaler_p = StandardScaler().fit(p[:, None])
        self.a_mean, self.a_std = A.mean(axis=0), A.std(axis=0) + 1e-30
        z = self.scaler_p.transform(p[:, None])
        self.gps = []
        for j in range(A.shape[1]):
            # paramètre standardisé : une longueur de corrélation < 0,1 n'aurait pas de sens avec ~10 points
            kernel = (ConstantKernel(1.0) * RBF(length_scale=1.0, length_scale_bounds=(0.1, 10.0))
                      + WhiteKernel(1e-6, (1e-10, 1e-1)))
            gp = GaussianProcessRegressor(kernel, n_restarts_optimizer=5, random_state=0)
            self.gps.append(gp.fit(z, (A[:, j] - self.a_mean[j]) / self.a_std[j]))
        return self

    def predict(self, p, return_std=False):
        z = self.scaler_p.transform(np.asarray(p, dtype=float)[:, None])
        out = [gp.predict(z, return_std=True) for gp in self.gps]
        A = np.stack([m for m, _ in out], axis=1) * self.a_std + self.a_mean  # (n_p, k)
        if return_std:
            return A, np.stack([s for _, s in out], axis=1) * self.a_std
        return A


class Metamodel:
    """Paramètre -> champ : POD des champs d'entraînement puis régression des coefficients."""

    def __init__(self, regressor, k):
        self.regressor, self.k = regressor, k

    def fit(self, p, X):
        self.pod = POD(X)
        self.k = min(self.k, X.shape[1])
        A = self.pod.project(X, self.k)          # (k, n)
        self.regressor.fit(p, A.T)
        return self

    def predict(self, p):
        p = np.atleast_1d(np.asarray(p, dtype=float))
        A = np.asarray(self.regressor.predict(p)).reshape(len(p), self.k)  # (n_p, k), même si k = 1
        return self.pod.reconstruct(A.T)
