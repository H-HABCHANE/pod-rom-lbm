"""Tests de active.py sur des champs synthétiques.
Exécuter : python -m unittest -v
"""

import unittest

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor

from active import (QoIModel, bayes_action, bayes_risk, pick_space_filling, pick_u_function,
                    pick_voi, realized_cost)

x = np.linspace(0, 1, 200)


def field(p):
    return (1 + 0.5 * p) * np.exp(-((x - 0.3 - 0.2 * p) ** 2) / 0.01) + p**2 * np.sin(4 * np.pi * x)


P = np.array([0.0, 0.3, 0.55, 1.0])
X = np.stack([field(p) for p in P], axis=1)
W = np.where((x > 0.4) & (x < 0.6), 1.0, 0.0) / 40


class TestDecision(unittest.TestCase):
    def test_bayes_action_threshold(self):
        # C_FA = 10, C_FF = 1 : on autorise seulement si P(q > s) < 1/11
        self.assertTrue(bayes_action(0.0, 1.0, 1.4))      # P = 0,081
        self.assertFalse(bayes_action(0.0, 1.0, 1.3))     # P = 0,097
        np.testing.assert_allclose(bayes_risk(0.0, 1e-9, 1.0), 0.0, atol=1e-12)
        np.testing.assert_allclose(bayes_risk(1.0, 1.0, 1.0), 0.5)

    def test_realized_cost(self):
        c = realized_cost(np.array([True, True, False, False]), np.array([2, 0, 2, 0]), 1.0)
        np.testing.assert_array_equal(c, [10, 0, 0, 1])


class TestTruncation(unittest.TestCase):
    def test_truncation_variance(self):
        # champs exactement dans un espace de dimension 2 : aucune erreur de troncature avec k = 2
        rng = np.random.default_rng(0)
        B = rng.standard_normal((200, 2))
        p = np.linspace(0, 1, 6)
        Xl = B @ np.stack([np.cos(p), np.sin(2 * p)])
        m = QoIModel(p, Xl, W, k_max=2)
        self.assertLess(m.trunc_var, 1e-20)
        # avec un seul mode gardé, l'erreur devient visible et sans correction elle est ignorée
        m1, m0 = QoIModel(p, Xl, W, k_max=1), QoIModel(p, Xl, W, k_max=1, model_error=False)
        self.assertGreater(m1.trunc_var, 0)
        self.assertGreater(m1.qoi([0.5])[1][0], m0.qoi([0.5])[1][0])


class TestQoIModel(unittest.TestCase):
    def setUp(self):
        self.m = QoIModel(P, X, W)

    def test_qoi_is_linear_functional_of_field(self):
        p = np.array([0.1, 0.7])
        mu, sd = self.m.qoi(p)
        np.testing.assert_allclose(mu, W @ self.m.field(p), rtol=1e-10)
        self.assertTrue(np.all(sd > 0))

    def test_lookahead_variance_matches_refit(self):
        """La baisse de variance de q prévue pour une simulation en x0 est celle obtenue en ajoutant
        réellement ce point aux processus gaussiens (hyperparamètres fixés)."""
        m, x0 = self.m, 0.8
        dec = np.linspace(0.05, 0.95, 6)                       # ni point simulé, ni x0
        _, sd = m.qoi(dec)
        c_dx = m._post_cov(dec, [x0])[:, :, 0]
        c_xx = m._post_cov([x0], [x0])[:, 0, 0] + m._noise
        st2 = ((m.wphi * m.gp.a_std) ** 2 * (c_dx**2 / c_xx[:, None]).T).sum(axis=1)

        z0 = m.gp.scaler_p.transform([[x0]])
        zd = m.gp.scaler_p.transform(dec[:, None])
        var_new = np.zeros(len(dec))
        for j, gp in enumerate(m.gp.gps):
            g = GaussianProcessRegressor(gp.kernel_, optimizer=None)
            g.fit(np.vstack([gp.X_train_, z0]), np.append(gp.y_train_, 0.0))  # la valeur n'importe pas
            var_new += (m.wphi[j] * m.gp.a_std[j] * g.predict(zd, return_std=True)[1]) ** 2
        np.testing.assert_allclose(sd**2 - st2, var_new + m.trunc_var, rtol=1e-5, atol=1e-14)

    def test_voi_nonnegative_and_monte_carlo(self):
        m, s = self.m, float(W @ field(0.7))
        dec = np.linspace(0.05, 0.95, 9)
        cand = np.array([0.15, 0.8])
        voi = m.value_of_information(cand, dec, s)
        self.assertTrue(np.all(voi >= -1e-12))
        # Monte-Carlo : tirer les coefficients en x0, refaire les processus gaussiens, risque moyen
        rng = np.random.default_rng(0)
        x0 = cand[1]
        A0, S0 = m.coeffs([x0])
        mu0, sd0 = m.qoi(dec)
        r0 = bayes_risk(mu0, sd0, s).sum()
        z0 = m.gp.scaler_p.transform([[x0]])
        zd = m.gp.scaler_p.transform(dec[:, None])
        gps = []
        for gp in m.gp.gps:
            gps.append(gp)
        risks = []
        for _ in range(400):
            a = A0[0] + S0[0] * rng.standard_normal(m.k)
            mu, var = m.wm * np.ones(len(dec)), np.zeros(len(dec))
            for j, gp in enumerate(gps):
                g = GaussianProcessRegressor(gp.kernel_, optimizer=None)
                y0 = (a[j] - m.gp.a_mean[j]) / m.gp.a_std[j]
                g.fit(np.vstack([gp.X_train_, z0]), np.append(gp.y_train_, y0))
                mj, sj = g.predict(zd, return_std=True)
                mu += m.wphi[j] * (mj * m.gp.a_std[j] + m.gp.a_mean[j])
                var += (m.wphi[j] * m.gp.a_std[j] * sj) ** 2
            risks.append(bayes_risk(mu, np.sqrt(var + m.trunc_var), s).sum())
        np.testing.assert_allclose(voi[1], r0 - np.mean(risks), atol=0.05 * r0 + 1e-3)

    def test_simulated_points_are_known(self):
        mu, sd = self.m.qoi(P)
        np.testing.assert_allclose(mu, W @ X)
        np.testing.assert_array_equal(sd, 0.0)
        # simuler en x supprime au moins le risque en x
        s = float(W @ field(0.7))
        dec = np.array([0.7])
        mu, sd = self.m.qoi(dec)
        voi = self.m.value_of_information(dec, dec, s)
        np.testing.assert_allclose(voi[0], bayes_risk(mu, sd, s)[0])

    def test_strategies_pick_sensible_points(self):
        cand = np.array([0.1, 0.45, 0.75, 0.9])
        self.assertEqual(pick_space_filling(self.m, cand, None, 0, None), 2)  # 0,75 : loin de 0,55 et 1
        s = float(W @ field(0.7))
        dec = np.linspace(0, 1, 9)
        i_u, i_v = pick_u_function(self.m, cand, dec, s, None), pick_voi(self.m, cand, dec, s, None)
        self.assertIn(cand[i_u], cand)
        self.assertIn(cand[i_v], cand)


if __name__ == "__main__":
    unittest.main()
