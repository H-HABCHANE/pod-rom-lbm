#!/bin/bash
# Génère la base de données : écoulement autour d'un cylindre pour plusieurs nombres de Reynolds,
# calculé avec le solveur Lattice Boltzmann (version OpenMP v1) du dépôt
# Simulation-de-fluide-par-la-m-thode-de-Boltzmann-sur-r-seau-LBM-du-CPU-au-multi-GPU.
# Usage : LBM_BIN=/chemin/vers/lbm_v1 ./scripts/run_sweep.sh
set -euo pipefail

LBM_BIN=${LBM_BIN:-$HOME/SimulationFluide/build-native/src/v1_omp/lbm_v1}
OUT=${OUT:-data/runs}

# Re d'entraînement puis Re de test (jamais vus par les métamodèles)
# puis les 22 Re ajoutés pour la partie C (apprentissage actif : 37 Re de 60 à 150 tous les 2,5)
RE_LIST=${RE_LIST:-"60 70 80 90 100 110 120 130 140 150 65 85 105 125 145
  62.5 67.5 72.5 75 77.5 82.5 87.5 92.5 95 97.5 102.5 107.5 112.5 115 117.5 122.5 127.5 132.5 135 137.5 142.5 147.5"}

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OMP_PROC_BIND=close
export OMP_PLACES=cores

mkdir -p "$OUT"
for re in $RE_LIST; do
  if [ -f "$OUT/re$re/meta.json" ]; then
    echo "Re=$re déjà calculé"
    continue
  fi
  echo "== Re=$re"
  "$LBM_BIN" --case cylinder --nx 480 --ny 168 --diameter 24 --umax 0.08 --re "$re" \
    --steps 120000 --frame-start 100000 --frame-every 100 --probe-every 10 \
    --out "$OUT/re$re" | tail -2
done
