"""Partie A : POD de l'écoulement instationnaire derrière le cylindre à Re = 100.

Entrée : data/snapshots_re100.npy (instantanés de vorticité), data/fields.npz (masque solide)
Sorties : results/pod_re100.csv, figures/a*_*.png
Exécuter : python pod_re100.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pod import POD, relative_error

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

S = np.load("data/snapshots_re100.npy").astype(np.float64)  # (n_t, ny, nx)
solid = np.load("data/fields.npz")["solid"]
fluid = ~solid.ravel()
n_t, ny, nx = S.shape
X = S.reshape(n_t, -1)[:, fluid].T  # (n_points, n_t) : une colonne par instantané


def to_image(v):
    img = np.full(ny * nx, np.nan)
    img[fluid] = v
    return img.reshape(ny, nx)


pod = POD(X)
energy = pod.energy()
fluct = X - pod.mean
print(f"{X.shape[0]} points fluides, {n_t} instantanés")

# Erreur de reconstruction avec k modes : sur le champ complet et sur la partie fluctuante
rows = []
for k in [1, 2, 3, 4, 6, 8, 10, 20, 40]:
    Xk = pod.reconstruct(pod.project(X, k))
    err_full = relative_error(X, Xk).mean()
    err_fluct = (np.linalg.norm(X - Xk, axis=0) / np.linalg.norm(fluct, axis=0)).mean()
    rows.append((k, energy[k - 1], err_full, err_fluct))
    print(f"k={k:2d}  énergie={100 * energy[k - 1]:8.4f} %  erreur champ={100 * err_full:7.3f} %  "
          f"erreur fluctuation={100 * err_fluct:7.3f} %")
np.savetxt("results/pod_re100.csv", np.array(rows), delimiter=",", fmt="%.6g",
           header="k,energy,rel_error_field,rel_error_fluctuation", comments="")
print("modes pour 99 % / 99.9 % de l'énergie fluctuante :", pod.n_modes_for(0.99), pod.n_modes_for(0.999))

# ---------- Figures ----------
extent = (0, nx, 0, ny)
kw = dict(origin="lower", extent=extent, cmap="RdBu_r")

# a1 : spectre d'énergie
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
e = pod.sigma**2 / np.sum(pod.sigma**2)
ax[0].semilogy(np.arange(1, 41), e[:40], "o-", ms=3)
ax[0].set(xlabel="mode k", ylabel="part d'énergie", title="Énergie de chaque mode")
ax[1].plot(np.arange(1, 41), 100 * energy[:40], "o-", ms=3)
ax[1].axhline(99, ls="--", c="gray", lw=0.8)
ax[1].set(xlabel="nombre de modes k", ylabel="énergie cumulée (%)", title="Énergie cumulée", ylim=(40, 101))
fig.tight_layout()
fig.savefig("figures/a1_energie.png", dpi=150)

# a2 : champ moyen et premiers modes
fig, axes = plt.subplots(3, 2, figsize=(11, 6))
panels = [(pod.mean[:, 0], "champ moyen")] + [(pod.modes[:, i], f"mode {i + 1} ({100 * e[i]:.1f} %)")
                                               for i in range(5)]
for a, (v, title) in zip(axes.ravel(), panels):
    img = to_image(v)
    lim = np.nanmax(np.abs(img)) * (0.25 if title == "champ moyen" else 1)
    a.imshow(img, vmin=-lim, vmax=lim, **kw)
    a.set_title(title, fontsize=10)
    a.set_xticks([]), a.set_yticks([])
fig.tight_layout()
fig.savefig("figures/a2_modes.png", dpi=150)

# a3 : coefficients temporels, les modes 1 et 2 forment une paire (portrait de phase circulaire)
A = pod.project(X, 4)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
t = np.arange(n_t)
for i in range(4):
    ax[0].plot(t, A[i], label=f"a{i + 1}")
ax[0].set(xlabel="instantané", ylabel="coefficient", title="Coefficients temporels")
ax[0].legend(fontsize=8, ncol=4)
ax[1].plot(A[0], A[1], ".", ms=3, label="a2 en fonction de a1")
ax[1].plot(A[0], A[2], ".", ms=3, label="a3 en fonction de a1")
ax[1].set(xlabel="a1", title="Portraits de phase")
ax[1].set_aspect("equal", adjustable="datalim")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/a3_coefficients.png", dpi=150)

# a4 : reconstruction d'un instantané avec 2 et 6 modes
j = n_t // 2
fig, axes = plt.subplots(3, 1, figsize=(7, 6.5))
lim = 0.02
for a, k in zip(axes, [None, 2, 6]):
    v = X[:, j] if k is None else pod.reconstruct(pod.project(X[:, [j]], k))[:, 0]
    title = "simulation LBM" if k is None else \
        f"POD {k} modes (erreur {100 * relative_error(X[:, [j]], v[:, None])[0]:.1f} %)"
    a.imshow(to_image(v), vmin=-lim, vmax=lim, **kw)
    a.set_title(title, fontsize=10)
    a.set_xticks([]), a.set_yticks([])
fig.tight_layout()
fig.savefig("figures/a4_reconstruction.png", dpi=150)
print("figures écrites dans figures/")
