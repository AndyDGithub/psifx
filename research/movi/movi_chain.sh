#!/bin/bash
# Avatar chain on the MoVi clips (prepare_clips.py), as on the talk-show (avatar_chain4.sh) up to the refitted
# avatars (sam3d_fixed): SAM3 tracking, people, SAM 3D Body on every frame, 2D reference, robust smoothing, body
# and hand refit. The face step is left out: it only changes the expression, never a body joint. No decor or render: the avatars are judged against the motion capture (movi_eval.py).
# Args: run folders relative to the repository, e.g. .e2e_outputs/movi/runs/S1_PG1. Each step is skipped when its
# output exists, so a stopped run starts again where it was. Stops at the first error (set -e, pipefail).
set -euo pipefail
cd /home/psifx/psifx
PY=/home/psifx/conda/envs/sam3d-body/bin/python; DEV=/home/psifx/conda/envs/psifx-dev/bin/python
W=research; C=.e2e_outputs/ext/ckpt/sam-3d-body-vith
N=/home/psifx/conda/envs/psifx-dev/lib/python3.11/site-packages/nvidia
keep() { grep -E "$1" || true; }  # a filter that finds nothing is not an error
step() { echo "[$(date +%H:%M:%S)] $P $1"; }
for P in "$@"; do
  [ -f "$P/input.mp4" ] || { echo "error: missing $P/input.mp4" >&2; exit 1; }
  step "SAM3 tracking"
  [ -d "$P/masks" ] || /home/psifx/conda/envs/psifx-dev/bin/psifx video tracking sam3 inference --video "$P/input.mp4" \
      --mask_dir "$P/masks" --text_prompt person --chunk_size 64 --device cuda > "$P/sam3.log" 2>&1
  step "people"
  [ -f "$P/people.json" ] || $PY $W/sam3d_body/people_from_tracks.py "$P" | tail -2
  step "SAM 3D Body, every frame"
  [ -d "$P/sam3d_params" ] || $PY $W/sam3d_body/run_tracks.py "$P" --repo .e2e_outputs/ext/sam-3d-body --checkpoint $C \
      --output_name sam3d_params > "$P/sam3d_params.log" 2>&1
  [ -d "$P/sam3d_people" ] || $PY $W/sam3d_body/apply_people.py "$P" --params sam3d_params --output sam3d_people | tail -1
  step "2D reference"
  [ -d "$P/hand_reference" ] || LD_LIBRARY_PATH=$N/cudnn/lib:$N/cublas/lib:$N/cuda_runtime/lib:$N/cufft/lib:$N/curand/lib:$N/cuda_nvrtc/lib \
      $DEV $W/sam3d_body/hand_reference.py "$P" --params sam3d_people 2>&1 | keep "^person|HANDS_OK|error"
  step "robust smoothing"
  [ -d "$P/sam3d_robust" ] || $PY $W/sam3d_body/smooth_params.py "$P" --checkpoint $C --params sam3d_people --grid 1 \
      --people "$P/people.json" --variants robust --keep robust --keep_dir sam3d_robust 2>&1 | keep "^(robust|error)"
  step "body refit"
  [ -d "$P/sam3d_body_fit" ] || $PY $W/sam3d_body/body_refit.py "$P" --checkpoint $C --params sam3d_robust \
      --output sam3d_body_fit --arms_temporal 5e3 --evaluate sam3d_people 2>&1 | keep "^[0-9] |BODY_REFIT_OK|error"
  step "hands"
  [ -d "$P/sam3d_fixed" ] || $PY $W/sam3d_body/hand_refit.py "$P" --checkpoint $C --params sam3d_body_fit \
      --output sam3d_fixed 2>&1 | keep "REFIT_OK|error"
  step "MOVI_RUN_OK"
done
echo MOVI_CHAIN_OK
