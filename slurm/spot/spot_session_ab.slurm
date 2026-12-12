#!/bin/bash -l
#SBATCH --job-name=spot_ab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=12:00:00
#SBATCH -A lilly-rob1
#SBATCH -p smallgpu
#SBATCH --gres=gpu:1
#SBATCH -o /scratch/gautschi/manors/logs/spot_ab_%j.out
#SBATCH -e /scratch/gautschi/manors/logs/spot_ab_%j.err
# The 2026-12-07 robot session's phys_grid vs phys A/B, in the occupancy-grid sim: same session flags
# (deploy/spot_session.py:arm_command), same walking warm start, SEEDS run side by side on one GPU.
set -euo pipefail
source /scratch/gautschi/manors/venvs/geogrid-py311/bin/activate
export HR_DIR=/scratch/gautschi/manors/hr_sim2real
export ROOT=${ROOT:-/scratch/gautschi/manors/spot_session_ab}
export WANDB_DIR=/scratch/gautschi/manors/wandb
export WANDB_CACHE_DIR=/scratch/gautschi/manors/wandb-cache
export PYTHONPATH="$HR_DIR:${PYTHONPATH:-}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset DISPLAY JAX_PLATFORMS JAX_PLATFORM_NAME
mkdir -p /scratch/gautschi/manors/logs "$WANDB_DIR" "$WANDB_CACHE_DIR" "$ROOT/logs"
cd "$HR_DIR"
# Session setup once: walking warm start, sim tag, default sim END/START, fence path along end-start.
python - <<'EOF'
import os
import deploy.spot_session as s
root = os.environ['ROOT']
if not os.path.exists(os.path.join(root, 'session.json')):
    s.run_session(root, 'sim', s.SimSessionClient, input_fn=lambda p: 'c' if '[c]reate' in p else '',
                  launch_fn=lambda r: 0, sim=True, pretrain_fn=s.pretrain_walk)
EOF
STEPS=${STEPS:-18000}
# CONFIGS="tag:flags;tag:flags" runs every config beside the others, saved as ${ARM}_${tag}_s$SEED; unset, one config.
IFS=';' read -r -a CFGS <<< "${CONFIGS:-:}"
for CFG in "${CFGS[@]}"; do
  TAG=${CFG%%:*}; FLAGS=${CFG#*:}
for SEED in ${SEEDS:-1 2 3}; do
  for ARM in ${ARMS:-phys_grid phys}; do
    NAME=${ARM}${TAG:+_$TAG}_s$SEED
    read -r -a CMD <<< "$(python -c "import json, shlex, deploy.spot_session as s; w = json.load(open('$ROOT/session.json')).get('warm_start'); print(shlex.join(s.arm_command('$ROOT', '$ARM', 'sim', $STEPS, None, w)))")"
    SPOT_ARM=$ARM "${CMD[@]}" --seed=$SEED --save_dir="$ROOT/runs/$NAME" ${EXTRA:-} $FLAGS > "$ROOT/logs/$NAME.log" 2>&1 &
  done
done
done
wait
