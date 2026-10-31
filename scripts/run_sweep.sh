#!/bin/bash
# Génère la base de données : écoulement autour d'un cylindre pour plusieurs nombres de Reynolds,
# calculé avec le solveur Lattice Boltzmann (version OpenMP v1) du dépôt
# Simulation-de-fluide-par-la-m-thode-de-Boltzmann-sur-r-seau-LBM-du-CPU-au-multi-GPU.
# Usage : LBM_BIN=/chemin/vers/lbm_v1 ./scripts/run_sweep.sh
set -euo pipefail

LBM_BIN=${LBM_BIN:-$HOME/SimulationFluide/build-native/src/v1_omp/lbm_v1}
OUT=${OUT:-data/runs}

# Re d'entraînement puis Re de test (jamais vus par les métamodèles)
RE_LIST=${RE_LIST:-"60 70 80 90 100 110 120 130 140 150 65 85 105 125 145"}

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
