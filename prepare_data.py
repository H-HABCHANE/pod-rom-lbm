"""Transforme les sorties brutes du solveur LBM (data/runs/re*/) en données compactes :
  data/fields.npz         champ moyen et champ RMS de vorticité pour chaque Re, masque solide
  data/fields_lf.npz      idem pour la basse fidélité (data/runs_lf/, maillage 2 fois plus grossier)
  data/snapshots_re100.npy  instantanés de vorticité à Re = 100 (partie A)
  results/strouhal.csv    période et nombre de Strouhal mesurés par la sonde

Exécuter : python prepare_data.py
"""

import glob
import json
import os

import numpy as np

RUNS = "data/runs"


def shedding_period(run):
    """Période de détachement (en pas de temps) à partir des passages par zéro de uy à la sonde."""
    p = np.genfromtxt(os.path.join(run, "probe.csv"), delimiter=",", names=True)
    meta = json.load(open(os.path.join(run, "meta.json")))
    m = p["step"] >= meta["steps"] * 5 // 6  # même fenêtre que les instantanés (dernier sixième)
    uy, step = p["uy"][m] - p["uy"][m].mean(), p["step"][m]
    up = step[1:][(uy[:-1] < 0) & (uy[1:] >= 0)]  # passages montants par zéro

    # Régime établi ? L'amplitude doit être la même sur les deux moitiés de la fenêtre.
    half = len(uy) // 2
    amp1, amp2 = np.ptp(uy[:half]), np.ptp(uy[half:])
    if abs(amp2 - amp1) > 0.01 * amp2:
        raise RuntimeError(f"{run} : oscillation non saturée (amplitude {amp1:.4f} puis {amp2:.4f}), "
                           "allonger la simulation")
    return np.diff(up).mean(), amp2


def main(RUNS=RUNS, out="data/fields.npz", strouhal="results/strouhal.csv"):
    os.makedirs("results", exist_ok=True)
    runs = sorted(glob.glob(f"{RUNS}/re*"), key=lambda r: float(r.split("re")[-1]))
    re_list, means, rms, rows = [], [], [], []
    for run in runs:
        meta = json.load(open(os.path.join(run, "meta.json")))
        frames = sorted(glob.glob(os.path.join(run, "frames", "*.npy")))
        steps = np.array([int(f[-11:-4]) for f in frames])
        period, amp = shedding_period(run)

        # Moyenne sur un nombre entier de périodes (les derniers instantanés)
        n_periods = int((steps[-1] - steps[0]) // period)
        keep = steps >= steps[-1] - n_periods * period
        W = np.stack([np.load(f) for f, k in zip(frames, keep) if k])  # (n, ny, nx)

        re = float(meta["re"])
        re_list.append(re)
        means.append(W.mean(axis=0))
        rms.append(W.std(axis=0))
        st = meta["diameter"] / (period * meta["u_in"])
        rows.append((re, period, st, amp, n_periods, len(W)))
        print(f"Re={re:5.0f}  période={period:7.1f} pas  St={st:.4f}  {n_periods} périodes, {len(W)} instantanés")

        if re == 100 and RUNS == "data/runs":
            np.save("data/snapshots_re100.npy", np.stack([np.load(f) for f in frames]).astype(np.float32))

    solid = np.load(os.path.join(runs[0], "solid.npy")).astype(bool)
    np.savez_compressed(out, re=np.array(re_list), mean=np.array(means),
                        rms=np.array(rms), solid=solid, meta=json.dumps(meta))
    np.savetxt(strouhal, np.array(rows), delimiter=",", fmt="%.6g",
               header="re,period_steps,strouhal,uy_amplitude,n_periods,n_snapshots", comments="")


if __name__ == "__main__":
    main()
    if os.path.isdir("data/runs_lf"):
        print("-- basse fidélité")
        main("data/runs_lf", "data/fields_lf.npz", "results/strouhal_lf.csv")
