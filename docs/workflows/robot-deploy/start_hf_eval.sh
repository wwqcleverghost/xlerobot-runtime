#!/usr/bin/env bash
# Real-robot handover eval of a model downloaded from HF into outputs/hf_models/<name>.
# Downloads it from HF wwqcleverghost/<name> first when it is not there yet.
# Usage: start_hf_eval.sh <name> [extra lerobot_record_eval args]
#   start_hf_eval.sh flow_h16_s8
#   start_hf_eval.sh react_h16_k4_s4
#   start_hf_eval.sh diffusion_handover_ema --policy.noise_scheduler_type=DDIM --policy.num_inference_steps=10
# RUN_NAME=<name> names the run dir / eval set when one model is tested several ways (default <name>).
#   RUN_NAME=v6-flow_h16_s8_progself_s2head PROGRESS_S2=head start_hf_eval.sh v6-flow_h16_s8_progself
# NUM_EPISODES=30 sets the trial count (default 10).
# ENCODE_EVERY=10: videos are encoded every that many trials (leftovers at exit). RESUME_DIR=<run dir> continues that run up to NUM_EPISODES.
# ROBOT_IP=127.0.0.1 when ports 5555/5556 are ssh-forwarded to the Orin (e.g. over the OrinNX-wired cable).
# FLOW and react_blocks need the checked-out code to contain bb9dd57b (branch diffusion-flow-react).
set -o pipefail

NAME=${1:?usage: $0 <model under outputs/hf_models> [extra args]}; shift
REPO=${REPO:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
PY=${PY:-/home/marmotlab/miniconda3/envs/lerobot-wwq/bin/python}
MODEL=$REPO/outputs/hf_models/$NAME
# Not downloaded yet: fetch wwqcleverghost/<name> from HF (final model only, no checkpoints; xet off, it stalls here).
[[ -f $MODEL/model.safetensors ]] || HF_HUB_DISABLE_XET=1 "$(dirname "$PY")/hf" download \
  "wwqcleverghost/$NAME" --local-dir "$MODEL" --exclude 'checkpoints/*'
[[ -f $MODEL/model.safetensors ]] || { echo "missing $MODEL/model.safetensors (not on HF as wwqcleverghost/$NAME?)"; exit 1; }
git -C "$REPO" merge-base --is-ancestor bb9dd57b HEAD \
  || { echo "checked-out code has no FLOW/REACT support: git checkout diffusion-flow-react"; exit 1; }

export PYTHONPATH=$REPO/src
export HF_DATASETS_CACHE=/tmp/handover-datasets-cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

TEST_STAMP=$(TZ=Asia/Singapore date +%Y%m%d_%H%M%S)
RUN=${RUN_NAME:-$NAME}
N=${NUM_EPISODES:-10}
TEST_RUN_DIR=$REPO/outputs/eval/${RUN}_${TEST_STAMP}
RESUME=()
if [[ -n $RESUME_DIR ]]; then  # continue an earlier run: same dir, repo id and log
  TEST_RUN_DIR=${RESUME_DIR%/}; TEST_STAMP=${TEST_RUN_DIR: -15}; RESUME=(--resume=true)
  [[ -d $TEST_RUN_DIR/dataset ]] || { echo "no dataset in $TEST_RUN_DIR"; exit 1; }
  printf '\n===== resume to %s trials %s =====\n' "$N" "$(date)" >> "$TEST_RUN_DIR/run.log"
fi
mkdir -p "$TEST_RUN_DIR"
printf '%s\n' "$TEST_RUN_DIR" > "$REPO/outputs/eval/active_run.txt"
printf '%s (model %s) %s PROGRESS_S2=%s: %s trials, at most 60 seconds per trial.\n' "$RUN" "$NAME" "$*" "${PROGRESS_S2:-off}" "$N"
printf 'Arms reset first. Place the object, then press Enter to start.\n'
printf 'Right arrow ends a trial; y/n records success/failure and starts the next trial.\n'
printf 'Esc stops during inference; Ctrl+C stops at any time.\n'
printf 'Results: %s/dataset/success.csv\n' "$TEST_RUN_DIR"

"$PY" -m lerobot.scripts.lerobot_record_eval \
  --robot.type=xlerobot_client \
  --robot.remote_ip=${ROBOT_IP:-192.168.47.113} \
  --robot.id=joyandai_xlerobot \
  --policy.path="$MODEL" \
  --policy.device=cuda \
  --dataset.repo_id=wwqcleverghost/eval_${RUN}_${TEST_STAMP} \
  --dataset.root="$TEST_RUN_DIR/dataset" \
  --dataset.single_task='Pick up the tape with the closer arm, hand it over to the other arm, place it on the table, then return both arms to the start position.' \
  --dataset.num_episodes=$N \
  --dataset.video_encoding_batch_size=${ENCODE_EVERY:-10} \
  --dataset.episode_time_s=60 \
  --dataset.push_to_hub=false \
  --display_data=true \
  --play_sounds=false \
  --max_arm_step=3.0 \
  --allow_base=false \
  "${RESUME[@]}" "$@" 2>&1 | tee -a "$TEST_RUN_DIR/run.log"
TEST_EXIT_CODE=${PIPESTATUS[0]}
printf '\nTest process exited with code %s. Results: %s\n' "$TEST_EXIT_CODE" "$TEST_RUN_DIR"
read -r -p 'Press Enter to close this terminal. ' _
exit "$TEST_EXIT_CODE"
