"""Tests de multifidelity.py sur des fonctions synthétiques.
Exécuter : python -m unittest -v
"""

import unittest

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from multifidelity import MFGP


def q_low(x):
    return np.sin((x - 60) / 20)


def q_high(x):
    return 2.0 * q_low(x) + 0.01 * (x - 105)


XL = np.linspace(60, 150, 15)
XH = np.array([62.0, 95.0, 120.0, 148.0])


def data():
    x = np.r_[XL, XH]
    f = np.r_[np.zeros(len(XL), int), np.ones(len(XH), int)]
    y = np.r_[q_low(XL), q_high(XH)]
    return x, f, y


def refit_fixed(m, x_new, f_new):
    """Même modèle, mêmes hyperparamètres, une observation de plus (sa valeur n'importe pas)."""
    g = MFGP(mf=m.mf)
    g.th, g.mx, g.sx, g.my, g.sy = m.th, m.mx, m.sx, m.my, m.sy
    g.z = np.r_[m.z, (x_new - m.mx) / m.sx]
    g.f = np.r_[m.f, f_new]
    K = g._k(g.z, g.f, g.z, g.f) + np.diag(g._noise(g.f) + 1e-10)
    g.c = cho_factor(K, lower=True)
    g.alpha = cho_solve(g.c, np.r_[m.yn, 0.0])
    return g


class TestMFGP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, f, y = data()
        cls.mf = MFGP(mf=True).fit(x, f, y)
        cls.sf = MFGP(mf=False).fit(XH, np.ones(len(XH), int), q_high(XH))

    def test_recovers_rho_and_beats_single_fidelity(self):
        self.assertAlmostEqual(self.mf.rho, 2.0, delta=0.2)
        xt = np.linspace(60, 150, 50)
        e_mf = np.abs(self.mf.predict(xt)[0] - q_high(xt)).max()
        e_sf = np.abs(self.sf.predict(xt)[0] - q_high(xt)).max()
        self.assertLess(e_mf, 0.2 * e_sf)

    def test_interpolates_high_fidelity_points(self):
        mu, sd = self.mf.predict(XH)
        np.testing.assert_allclose(mu, q_high(XH), atol=1e-3)
        self.assertTrue(np.all(sd < 1e-2))

    def test_lookahead_matches_refit_both_fidelities(self):
        dec = np.array([70.0, 104.0, 133.0])
        for m in (self.mf, self.sf):
            for f0 in ((0, 1) if m.mf else (1,)):
                x0 = 110.0
                _, sd = m.predict(dec)
                c_dx = m._post_cov(dec, 1, [x0], f0)[:, 0]
                c_xx = m._post_cov([x0], f0, [x0], f0)[0, 0] + m._noise(np.array([f0]))[0] + 1e-10
                var_pred = sd**2 - c_dx**2 / c_xx * m.sy**2
                _, sd_new = refit_fixed(m, x0, f0).predict(dec)
                np.testing.assert_allclose(var_pred, sd_new**2, rtol=1e-4, atol=1e-12)

    def test_voi(self):
        dec = np.linspace(60, 150, 19)
        s = float(q_high(100.0))
        v = self.mf.value_of_information([100.0, 100.0, 61.0], [0, 1, 1], dec, s)
        self.assertTrue(np.all(v >= -1e-12))
        self.assertGreater(v[1], v[2])     # simuler près du seuil apporte plus que loin de lui


if __name__ == "__main__":
    unittest.main()
