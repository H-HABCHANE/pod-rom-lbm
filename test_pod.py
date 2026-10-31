"""Tests de pod.py sur des champs synthétiques dont la solution est connue.
Exécuter : python -m unittest -v
"""

import unittest

import numpy as np

from pod import POD, GaussianProcess, LinearInterp, Metamodel, Polynomial, RBFInterp, relative_error

x = np.linspace(0, 1, 300)


def field(p):
    """Champ paramétré lisse : une bosse dont la position et l'amplitude dépendent de p."""
    return (1 + 0.5 * p) * np.exp(-((x - 0.3 - 0.2 * p) ** 2) / 0.01) + p**2 * np.sin(4 * np.pi * x)


class TestPOD(unittest.TestCase):
    def test_modes_orthonormal_and_exact_reconstruction(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((50, 12))
        pod = POD(X)
        np.testing.assert_allclose(pod.modes.T @ pod.modes, np.eye(12), atol=1e-12)
        A = pod.project(X, 12)
        np.testing.assert_allclose(pod.reconstruct(A), X, atol=1e-12)

    def test_travelling_wave_has_two_modes(self):
        # grilles périodiques (sans le point final) : les deux modes ont alors exactement la même énergie
        xp = np.linspace(0, 1, 300, endpoint=False)
        t = np.linspace(0, 1, 64, endpoint=False)
        X = np.sin(2 * np.pi * (xp[:, None] - t[None, :]))
        pod = POD(X, center=False)
        self.assertEqual(pod.n_modes_for(1 - 1e-10), 2)
        self.assertAlmostEqual(pod.sigma[0], pod.sigma[1], places=8)  # modes en paire

    def test_projection_error_matches_discarded_energy(self):
        rng = np.random.default_rng(1)
        X = rng.standard_normal((40, 10)) @ np.diag(2.0 ** -np.arange(10)) @ rng.standard_normal((10, 10))
        pod = POD(X)
        k = 4
        R = X - pod.reconstruct(pod.project(X, k))
        self.assertAlmostEqual(np.linalg.norm(R) ** 2, np.sum(pod.sigma[k:] ** 2), places=8)


class TestMetamodels(unittest.TestCase):
    def test_all_regressors_predict_unseen_parameter(self):
        p_train = np.linspace(0, 1, 11)
        X_train = np.stack([field(p) for p in p_train], axis=1)
        p_test = np.array([0.15, 0.55, 0.85])
        X_test = np.stack([field(p) for p in p_test], axis=1)
        for reg, tol in [(LinearInterp(), 0.2), (Polynomial(3), 0.2), (RBFInterp(), 0.05),
                         (GaussianProcess(), 0.05)]:
            mm = Metamodel(reg, k=8).fit(p_train, X_train)
            err = relative_error(X_test, mm.predict(p_test))
            self.assertLess(err.max(), tol, reg.name)

    def test_single_mode(self):
        p_train = np.linspace(0, 1, 6)
        X_train = np.stack([(1 + p) * np.sin(np.pi * x) for p in p_train], axis=1)  # rang 1 une fois centré
        for reg in [LinearInterp(), Polynomial(3), RBFInterp(), GaussianProcess()]:
            mm = Metamodel(reg, k=1).fit(p_train, X_train)
            pred = mm.predict([0.3, 0.7])
            self.assertEqual(pred.shape, (len(x), 2), reg.name)
            np.testing.assert_allclose(pred[:, 0], 1.3 * np.sin(np.pi * x), atol=1e-3, err_msg=reg.name)

    def test_training_points_are_reproduced_by_interpolants(self):
        p_train = np.linspace(0, 1, 6)
        X_train = np.stack([field(p) for p in p_train], axis=1)
        for reg in [LinearInterp(), RBFInterp()]:
            mm = Metamodel(reg, k=6).fit(p_train, X_train)
            np.testing.assert_allclose(mm.predict(p_train), X_train, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
