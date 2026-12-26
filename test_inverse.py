"""Tests de inverse.py sur des cas dont la réponse est connue.
Exécuter : python -m unittest -v
"""

import unittest

import numpy as np

import inverse
from inverse import CAPTEURS, DT, DUREE, NOEUDS_T, Solveur, charges, loi_a_priori, matrice_G, observateur
from thermique import Paroi, bdf2, chapeaux, formes_flux


class TestInverse(unittest.TestCase):
    def test_decalage_des_reponses(self):
        """G construite par décalage = simulation directe d'un flux quelconque."""
        rng = np.random.default_rng(0)
        A = rng.standard_normal((6, 6))
        M, K = np.eye(6), 0.05 * (A @ A.T + np.eye(6))
        F, C = rng.standard_normal((6, 3)), rng.standard_normal((2, 6))
        inv = lambda A: np.linalg.inv(A).__matmul__
        G = matrice_G(bdf2(M, K, charges(F), DT, lambda T: C @ T, inv))
        a = rng.standard_normal((len(NOEUDS_T), 3))
        phi = chapeaux(np.arange(1, int(DUREE / DT) + 1) * DT, NOEUDS_T)
        y = bdf2(M, K, [F @ (p @ a) for p in phi], DT, lambda T: C @ T, inv)[1::2].ravel()
        self.assertLess(np.abs(G @ a.ravel() - y).max() / np.abs(y).max(), 0.01)

    def test_posterior_contre_formule_directe(self):
        rng = np.random.default_rng(1)
        m0, P0 = loi_a_priori()
        Gs = [rng.standard_normal((30, len(m0))) * 1e-5 for _ in range(2)]
        y, E = 3 * rng.standard_normal(30) + Gs[0] @ m0, np.diag(rng.uniform(0, 1, 30))
        O = observateur(CAPTEURS[:3], np.array([12.0, 47.0]))
        mu, sd, _, _, poids = Solveur([(0.3, 20), (0.3, 30)], Gs, E).predit(y, O)
        R, lv, ms, vs = inverse.BRUIT**2 * np.eye(30) + E, [], [], []
        for G in Gs:
            S = G @ P0 @ G.T + R
            r = y - G @ m0
            lv.append(-0.5 * (r @ np.linalg.solve(S, r) + np.linalg.slogdet(S)[1]))
            ms.append(O @ (m0 + P0 @ G.T @ np.linalg.solve(S, r)))
            vs.append(np.diag(O @ (P0 - P0 @ G.T @ np.linalg.solve(S, G @ P0)) @ O.T))
        w = np.exp(np.array(lv) - max(lv))
        w /= w.sum()
        np.testing.assert_allclose(poids, w, rtol=1e-6)
        np.testing.assert_allclose(mu, w @ np.array(ms), rtol=1e-6)
        np.testing.assert_allclose(sd**2, w @ (np.array(vs) + (np.array(ms) - mu) ** 2), rtol=1e-4)

    def test_identification_a_flux_connu(self):
        """Petit modèle à deux paramètres : l'estimation retrouve les vraies valeurs, à l'incertitude annoncée près."""
        t = np.arange(1, 61) * 2.0

        def modele(th):
            return 100 * (1 - np.exp(-t * th[0] / 10)) * np.exp(-th[1] * t / 1e4)

        rng, z = np.random.default_rng(3), []
        for _ in range(60):
            est, cov = inverse.identifie(modele, modele((0.35, 25.0)) + inverse.BRUIT * rng.standard_normal(60))
            z.append((est - [0.35, 25.0]) / np.sqrt(np.diag(cov)))
        self.assertLess(np.abs(np.mean(z, 0)).max(), 0.45)
        self.assertTrue(((np.std(z, 0) > 0.75) & (np.std(z, 0) < 1.3)).all())

    def test_observateur(self):
        a = np.random.default_rng(2).standard_normal((len(NOEUDS_T), 25))
        v = observateur(np.array([[0.03, 0.06]]), np.array([25.0])) @ a.ravel()
        np.testing.assert_allclose(v, (a[2] + a[3]) / 2 @ formes_flux(np.array([0.03]), np.array([0.06]))[0])

    def test_capteurs_sur_la_face_froide(self):
        C = Paroi(0.5).mesure(CAPTEURS)
        np.testing.assert_allclose(np.asarray(C.sum(1)).ravel(), 1)


if __name__ == "__main__":
    unittest.main()
