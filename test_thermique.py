"""Tests de thermique.py contre des solutions exactes et des bilans.
Exécuter : python -m unittest -v
"""

import unittest

import numpy as np

from thermique import (EP_METAL, EP_PROTECTION, K_M, L, RHOC_M, RHOC_P, Paroi, Reduit, assemble_volume, base_pod, bdf2,
                       formes_flux, gradient_conjugue, maille, masse_surface)


class TestElementsFinis(unittest.TestCase):
    def test_deux_couches_stationnaire_exact(self):
        """Mur à deux couches : T affine par morceaux, donc exacte en P1."""
        s = np.linspace(0, 0.02, 4)
        P, tets, cubes = maille(s, s, np.linspace(0, 0.008, 9))
        k = np.where(P[tets][:, :, 2].mean(1) > 0.004, 0.3, 7.0)
        K = assemble_volume(P, tets, k, k)[1]
        bas = cubes[np.isclose(P[cubes[:, 0], 2], 0)][:, :4]
        haut = cubes[np.isclose(P[cubes[:, 4], 2], 0.008)][:, 4:]
        H, S = (masse_surface(P, np.concatenate([f[:, t] for t in ((0, 1, 3), (0, 2, 3))])) for f in (bas, haut))
        q, h = 2e4, 50.0
        T = np.linalg.solve((K + h * H).toarray(), S @ np.full(len(P), q))
        z = P[:, 2]
        exact = q / h + q * np.minimum(z, 0.004) / 7.0 + q * np.maximum(z - 0.004, 0) / 0.3
        np.testing.assert_allclose(T, exact, rtol=1e-10)

    def test_mode_3d_ordre_2(self):
        """Montée d'un mode cos.cos.cos dans un cube isolé : l'erreur L2 est divisée par presque 4 avec h/2, dt/2."""
        erreurs = []
        for n in (12, 24):
            s = np.linspace(0, 1, n + 1)
            P, tets, _ = maille(s, s, s)
            un = np.ones(len(tets))
            M, K = assemble_volume(P, tets, un, un)
            mode = np.cos(np.pi * P).prod(1)
            w, pas = 3 * np.pi**2, 10 * n // 6  # T = (1 - exp(-w t)) mode, jusqu'à w t = 1
            T = bdf2(M, K, [w * (M @ mode)] * pas, 1 / w / pas, None, gradient_conjugue)
            e = T[-1] - (1 - np.exp(-1.0)) * mode
            erreurs.append(np.sqrt(e @ (M @ e)))
        self.assertGreater(erreurs[0] / erreurs[1], 3.7)


class TestParoi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Paroi(0.5)

    def test_volume_surface_flux(self):
        p, un = self.p, np.ones(self.p.n)
        attendu = L * L * (RHOC_P * EP_PROTECTION + RHOC_M * EP_METAL) + RHOC_M * L * 0.010 * 0.012
        self.assertAlmostEqual(un @ p.M @ un / attendu, 1, places=10)
        self.assertAlmostEqual(un @ p.H @ un, L * L + 2 * L * 0.012, places=10)  # dessous + bout + deux côtés
        self.assertAlmostEqual(p.F.sum(), L * L, places=12)
        self.assertLess(np.abs(p.raideur(0.3, 0) @ un).max(), 1e-10)
        np.testing.assert_allclose(formes_flux(np.array([0.03]), np.array([0.08])).sum(), 1)

    def test_bilan_energie_stationnaire(self):
        p = self.p
        T = p.simule(0.3, 40.0, [p.F @ np.full(25, 1e4)] * 3, 1e7)[-1]
        self.assertAlmostEqual(40.0 * np.ones(p.n) @ (p.H @ T) / (1e4 * L * L), 1, places=6)

    def test_capteur_reproduit_un_champ_affine(self):
        pts = np.array([[0.013, 0.027], [0.05, 0.0713]])
        champ = 3 * self.p.P[:, 0] - self.p.P[:, 1]
        np.testing.assert_allclose(self.p.mesure(pts) @ champ, 3 * pts[:, 0] - pts[:, 1])

    def test_modele_reduit(self):
        p = self.p
        charge = [p.F] * 30
        X = p.simule(0.3, 20.0, charge, 4.0)
        V, sigma = base_pod(p.M, X.transpose(1, 0, 2).reshape(p.n, -1), 300)
        np.testing.assert_allclose(V.T @ (p.M @ V), np.eye(V.shape[1]), atol=1e-8)
        rom = Reduit(p, V)
        err = []
        for r in (10, 60, V.shape[1]):
            m = rom.tronque(r)
            Y = np.einsum("nr,trj->tnj", m.V, m.simule(0.3, 20.0, [m.F] * 30, 4.0))
            err.append(np.linalg.norm(Y - X) / np.linalg.norm(X))
        self.assertGreater(err[0], err[1])
        self.assertLess(err[2], 1e-4)
        self.assertTrue(K_M > 0 and (np.diff(sigma) <= 1e-9 * sigma[0]).all())


if __name__ == "__main__":
    unittest.main()
