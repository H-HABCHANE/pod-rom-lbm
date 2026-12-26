"""Conduction instationnaire 3D par éléments finis P1 et modèle réduit POD-Galerkin.

Paroi carrée : protection isolante chauffée par-dessus, métal dessous avec un raidisseur, échange convectif
avec l'air côté métal. T est l'écart à l'ambiante.
    M dT/dt + (kp K_p + K_m + h H) T = somme_j a_j(t) F_j
kp : conductivité de la protection, h : coefficient d'échange, a_j(t) : flux reçu aux 25 points de contrôle.
Temps : BDF2, premier pas Euler implicite.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

L = 0.10  # côté de la paroi (m)
EP_PROTECTION, EP_METAL = 0.004, 0.004
HAUTEUR_RAID, LARGEUR_RAID = 0.012, 0.010
RHOC_P, RHOC_M, K_M = 1.5e6, 2.4e6, 7.0  # protection ; métal de type titane (J/m3/K, W/m/K)
NOEUDS_FLUX = np.linspace(0.0, L, 5)  # grille 5 x 5 des points de contrôle du flux
KUHN = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)]
FACE = [(0, 1, 3), (0, 2, 3)]  # triangles de la face z du cube, compatibles avec KUHN


def maille(xs, ys, zs, garde=None):
    """Grille -> tétraèdres (6 par cube). garde(cx, cy, cz) choisit les cubes conservés."""
    nx, ny, nz = len(xs), len(ys), len(zs)
    i, j, k = (a.ravel() for a in np.meshgrid(range(nx - 1), range(ny - 1), range(nz - 1), indexing="ij"))
    if garde is not None:
        ok = garde((xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2, (zs[k] + zs[k + 1]) / 2)
        i, j, k = i[ok], j[ok], k[ok]
    coins = np.stack([(i + (c & 1)) * ny * nz + (j + (c >> 1 & 1)) * nz + k + (c >> 2) for c in range(8)], 1)
    utiles, coins = np.unique(coins, return_inverse=True)
    coins = coins.reshape(-1, 8)
    P = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)[utiles]
    return P, np.concatenate([coins[:, t] for t in KUHN]), coins


def assemble_volume(P, tets, rhoc, k):
    """Matrices de masse et de raideur ; rhoc et k constants par tétraèdre."""
    X = P[tets]
    J = X[:, 1:] - X[:, :1]
    vol = np.abs(np.linalg.det(J)) / 6
    G = np.linalg.inv(J).transpose(0, 2, 1)
    G = np.concatenate([-G.sum(1, keepdims=True), G], 1)
    Ke = (k * vol)[:, None, None] * (G @ G.transpose(0, 2, 1))
    Me = (rhoc * vol)[:, None, None] * (np.ones((4, 4)) + np.eye(4)) / 20
    I, Jc = np.repeat(tets, 4, 1).ravel(), np.tile(tets, 4).ravel()
    n = len(P)
    return tuple(sp.csc_matrix((A.ravel(), (I, Jc)), shape=(n, n)) for A in (Me, Ke))


def masse_surface(P, tri):
    X = P[tri]
    aire = np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1) / 2
    Me = aire[:, None, None] * (np.ones((3, 3)) + np.eye(3)) / 12
    n = len(P)
    return sp.csc_matrix((Me.ravel(), (np.repeat(tri, 3, 1).ravel(), np.tile(tri, 3).ravel())), shape=(n, n))


def chapeaux(s, noeuds):
    """Fonctions affines par morceaux (« chapeaux ») des noeuds, évaluées en s : (len(s), len(noeuds))."""
    return np.stack([np.interp(s, noeuds, e) for e in np.eye(len(noeuds))], 1)


def formes_flux(x, y):
    return np.einsum("ni,nj->nij", chapeaux(x, NOEUDS_FLUX), chapeaux(y, NOEUDS_FLUX)).reshape(len(x), -1)


class Paroi:
    """Modèle complet. raf = 1 : maillage de référence ; plus grand : plus fin."""

    def __init__(self, raf=1.0):
        n = 2 * int(round(20 * raf))  # pair : bords du raidisseur et points de contrôle sur la grille
        xs = np.linspace(0, L, n + 1)
        a, b = (L - LARGEUR_RAID) / 2, (L + LARGEUR_RAID) / 2
        gauche = np.linspace(0, a, int(round(0.45 * n)) + 1)
        milieu = np.linspace(a, b, 2 * max(1, int(round(0.05 * n))) + 1)
        ys = np.concatenate([gauche, milieu[1:], L - gauche[::-1][1:]])
        zs = np.concatenate([np.linspace(-HAUTEUR_RAID, 0, int(round(6 * raf)) + 1)[:-1],
                             np.linspace(0, EP_METAL, int(round(4 * raf)) + 1)[:-1],
                             np.linspace(EP_METAL, EP_METAL + EP_PROTECTION, int(round(8 * raf)) + 1)])
        P, tets, cubes = maille(xs, ys, zs, lambda cx, cy, cz: (cz > 0) | (abs(cy - L / 2) < LARGEUR_RAID / 2))
        prot = P[tets][:, :, 2].mean(1) > EP_METAL
        zero = np.zeros(len(tets))
        self.P, self.n = P, len(P)
        self.M, self.Km = assemble_volume(P, tets, np.where(prot, RHOC_P, RHOC_M), np.where(prot, zero, K_M))
        self.Kp = assemble_volume(P, tets, zero, prot.astype(float))[1]
        haut = cubes[np.isclose(P[cubes[:, 4], 2], EP_METAL + EP_PROTECTION)][:, 4:]
        dessous = cubes[np.isclose(P[cubes[:, 0], 2], 0) & (abs(P[cubes[:, :4], 1].mean(1) - L / 2) > LARGEUR_RAID / 2)]
        bout = cubes[np.isclose(P[cubes[:, 0], 2], -HAUTEUR_RAID)]
        cote_b = cubes[(P[cubes[:, 7], 2] < 1e-9) & np.isclose(P[cubes[:, 0], 1], a)][:, [0, 1, 4, 5]]
        cote_h = cubes[(P[cubes[:, 7], 2] < 1e-9) & np.isclose(P[cubes[:, 2], 1], b)][:, [2, 3, 6, 7]]
        froid = np.concatenate([dessous[:, :4], bout[:, :4], cote_b, cote_h])
        self.H = masse_surface(P, np.concatenate([froid[:, t] for t in FACE]))
        self.S = masse_surface(P, np.concatenate([haut[:, t] for t in FACE]))
        self.F = self.S @ formes_flux(P[:, 0], P[:, 1])

    def raideur(self, kp, h):
        return kp * self.Kp + self.Km + h * self.H

    def mesure(self, pts):
        """Matrice d'observation : interpolation trilinéaire dans la couche de métal, face z = 0."""
        dessous = np.flatnonzero(np.isclose(self.P[:, 2], 0))
        xs, ys = np.unique(self.P[dessous, 0]), np.unique(self.P[dessous, 1])
        num = np.empty((len(xs), len(ys)), int)
        num[np.searchsorted(xs, self.P[dessous, 0]), np.searchsorted(ys, self.P[dessous, 1])] = dessous
        W = np.einsum("pi,pj->pij", chapeaux(pts[:, 0], xs), chapeaux(pts[:, 1], ys)).reshape(len(pts), -1)
        C = np.zeros((len(pts), self.n))
        C[:, num.ravel()] = W
        return sp.csr_matrix(C)

    def simule(self, kp, h, charges, dt, sortie=None, solveur=None):
        """charges : seconds membres (n, m) successifs. Rend sortie(T) à chaque pas : (pas, ..., m)."""
        return bdf2(self.M, self.raideur(kp, h), charges, dt, sortie, solveur or direct)


def direct(A):
    """Factorisation LU creuse : rentable avec beaucoup de seconds membres."""
    return spl.splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                    options={"SymmetricMode": True}).solve


def gradient_conjugue(A):
    """Un seul second membre, maillage fin : peu de mémoire, départ depuis le pas précédent."""
    A, D, x = A.tocsr(), sp.diags(1 / A.diagonal()), [None]

    def resout(b):
        x[0], info = spl.cg(A, b, x0=x[0], rtol=1e-9, M=D, maxiter=5000)
        if info:
            raise RuntimeError("gradient conjugué non convergé")
        return x[0]

    return resout


def bdf2(M, K, charges, dt, sortie, factorise):
    """charges : suite des seconds membres aux instants dt, 2 dt, ... T(0) = 0."""
    s1, s2 = factorise(M / dt + K), factorise(1.5 * M / dt + K)
    prec = avant = None
    res = []
    for b in charges:
        if prec is None:
            T = s1(b)
            avant = np.zeros_like(T)
        else:
            T = s2(b + M @ (2 * prec - 0.5 * avant) / dt)
            avant = prec
        prec = T
        res.append(T if sortie is None else sortie(T))
    return np.array(res)


class Reduit:
    """Projection de Galerkin sur r modes POD, orthonormés pour la masse (énergie thermique)."""

    def __init__(self, paroi, V):
        self.V = V
        self.M, self.Kp, self.Km, self.H = (V.T @ (A @ V) for A in (paroi.M, paroi.Kp, paroi.Km, paroi.H))
        self.F = V.T @ paroi.F

    def tronque(self, r):
        m = object.__new__(Reduit)
        m.V, m.F = self.V[:, :r], self.F[:r]
        m.M, m.Kp, m.Km, m.H = (A[:r, :r] for A in (self.M, self.Kp, self.Km, self.H))
        return m

    def simule(self, kp, h, charges, dt, sortie=None):
        return bdf2(self.M, kp * self.Kp + self.Km + h * self.H, charges, dt, sortie,
                    lambda A: np.linalg.inv(A).__matmul__)


def base_pod(M, X, rmax):
    """Modes POD de X pour le produit scalaire de M, par la méthode des instantanés."""
    val, U = np.linalg.eigh(X.T @ (M @ X))
    val, U = val[::-1], U[:, ::-1]
    r = min(rmax, int((val > 1e-13 * val[0]).sum()))
    V = X @ (U[:, :r] / np.sqrt(val[:r]))
    R = np.linalg.cholesky(V.T @ (M @ V))  # orthonormalité rétablie malgré les arrondis
    return np.linalg.solve(R, V.T).T, np.sqrt(np.maximum(val, 0))
