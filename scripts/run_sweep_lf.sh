#!/bin/bash
# Basse fidélité (partie D) : même écoulement sur un maillage 2 fois plus grossier (D = 12 au lieu de 24),
# même durée physique (400 D/U) et même fenêtre de mesure, pour environ 8 fois moins de calcul.
# Usage : LBM_BIN=/chemin/vers/lbm_v1 ./scripts/run_sweep_lf.sh
set -euo pipefail

LBM_BIN=${LBM_BIN:-$HOME/SimulationFluide/build-native/src/v1_omp/lbm_v1}
OUT=${OUT:-data/runs_lf}
RE_LIST=${RE_LIST:-$(python3 -c "print(' '.join(f'{60 + 2.5 * i:g}' for i in range(37)))")}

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
  "$LBM_BIN" --case cylinder --nx 240 --ny 84 --diameter 12 --umax 0.08 --re "$re" \
    --steps 60000 --frame-start 50000 --frame-every 50 --probe-every 5 \
    --out "$OUT/re$re" | tail -n 2
done
