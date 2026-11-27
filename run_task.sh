#!/usr/bin/env bash
# Train one saved task with a miner repo, the way the validator's trainer does.
#
#   ./run_task.sh TASK_ID TRAINER_REPO_DIR RUN_TAG [GPU_IDS]
#   e.g. ./run_task.sh 4b491d44-5a75-4794-b2cf-b134b5d506fa ~/pub-10191 baseline-e384129 0
#
# Mirrors trainer/runtime.py: anonymized model dir (+ config.json _name_or_path scrubbed),
# /cache read-only, /app/checkpoints read-write, no network, all caps dropped, BASELINE_STATS_PATH,
# exact --hours-to-complete, 110 GB RAM + 24 CPUs per GPU. The run is killed at hours_to_complete.
# Needs: docker + nvidia-container-toolkit, python3 with huggingface_hub, HF_TOKEN for gated models.
set -euo pipefail

TASK_ID=$1; REPO=$(cd "$2" && pwd); TAG=$3; GPUS=${4:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
TASK_DIR=$HERE/tasks/$TASK_ID
[ -f "$TASK_DIR/meta.json" ] || { echo "run: python3 fetch_task.py $TASK_ID first"; exit 1; }
meta() { python3 -c "import json,sys; print(json.load(open('$TASK_DIR/meta.json'))$1)"; }

MODEL=$(meta "['train_model']")
HOURS=$(meta "['hours_to_complete']")
TASK_TYPE=$(meta "['task_type']")
DATASET_TYPE=$(python3 -c "import json; print(json.dumps(json.load(open('$TASK_DIR/meta.json'))['dataset_type']))")
USE_KL=$(meta "['use_kl']"); KL_COEF=$(meta "['kl_coef']")
N_GPUS=$(awk -F, '{print NF}' <<< "$GPUS")
REPO_NAME="harness-$TAG-${TASK_ID:0:8}"

CACHE=$HERE/cache
RUN_DIR=$HERE/runs/$TAG/$TASK_ID
mkdir -p "$CACHE/models" "$CACHE/datasets" "$RUN_DIR/checkpoints"

# Model: production passes an anonymous 16-hex name when model-prep ran; mimic that.
ANON=$(python3 -c "import hashlib; print(hashlib.sha256(b'god-harness' + '$MODEL'.encode()).hexdigest()[:16])")
if [ ! -d "$CACHE/models/$ANON" ]; then
  echo "downloading $MODEL -> cache/models/$ANON"
  python3 - "$MODEL" "$CACHE/models/$ANON" <<'EOF'
import json, os, sys
from huggingface_hub import snapshot_download
repo, dst = sys.argv[1], sys.argv[2]
snapshot_download(repo, local_dir=dst, token=os.environ.get("HF_TOKEN"),
                  ignore_patterns=["*.pth", "*.pt", "original/*", "*.gguf", "*.onnx", "*.msgpack", "*.h5", "*.py"])
cfg = os.path.join(dst, "config.json")
c = json.load(open(cfg)); c.pop("_name_or_path", None); json.dump(c, open(cfg, "w"), indent=2)
EOF
fi
cp -n "$TASK_DIR/train_data.json" "$CACHE/datasets/${TASK_ID}_train_data.json"
cp "$TASK_DIR/baseline_stats.json" "$CACHE/baseline_stats_${TASK_ID}.json"

# The Dockerfile COPYs scripts/ BEFORE the 30-60 min dependency installs, so building per commit would
# reinstall everything on every code change. Build once per (Dockerfile + training_requirements.txt) and
# mount this run's scripts/ over /workspace/scripts instead — same result while those two files are unchanged.
DEPS=$(cat "$REPO/dockerfiles/standalone-text-trainer.dockerfile" "$REPO/scripts/training_requirements.txt" | sha256sum | cut -c1-12)
IMAGE=harness-trainer:deps-$DEPS
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "building $IMAGE (first time for these dependencies: 30-60 min)"
  docker build -t "$IMAGE" -f "$REPO/dockerfiles/standalone-text-trainer.dockerfile" "$REPO"
fi
rm -rf "$RUN_DIR/scripts" && cp -a "$REPO/scripts" "$RUN_DIR/scripts"  # writable copy: the trainer writes datasets/ here
COMMIT=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo nogit)
[ -z "$(git -C "$REPO" status --porcelain 2>/dev/null)" ] || COMMIT="$COMMIT-dirty"

KL_ENV=()
if [ "$USE_KL" = "True" ]; then KL_ENV=(-e USE_KL=1 -e KL_COEF="$KL_COEF"); fi

LIMIT=$(python3 -c "print(int($HOURS * 3600))")
echo "$(date -u +%FT%TZ) start $TASK_ID tag=$TAG commit=$COMMIT model=$MODEL hours=$HOURS gpus=$GPUS image=$IMAGE" | tee "$RUN_DIR/run.txt"
START=$(date +%s)
set +e
timeout --signal=KILL "$LIMIT" docker run --rm --name "harness-$TAG-${TASK_ID:0:8}" \
  --gpus "\"device=$GPUS\"" --security-opt=no-new-privileges --cap-drop=ALL --network none \
  --memory=$((110 * N_GPUS))g --cpus=$((24 * N_GPUS)) --shm-size=64g \
  -v "$CACHE:/cache:ro" -v "$RUN_DIR/checkpoints:/app/checkpoints:rw" -v "$RUN_DIR/scripts:/workspace/scripts:rw" \
  -e BASELINE_STATS_PATH="/cache/baseline_stats_${TASK_ID}.json" \
  -e WANDB_MODE=offline -e WANDB_DIR=/app/checkpoints/wandb_logs \
  -e SN56_VERBOSE=1 "${KL_ENV[@]}" \
  "$IMAGE" \
  --task-id "$TASK_ID" --model "$ANON" --dataset "/cache/datasets/${TASK_ID}_train_data.json" \
  --dataset-type "$DATASET_TYPE" --task-type "$TASK_TYPE" --file-format s3 \
  --expected-repo-name "$REPO_NAME" --hours-to-complete "$HOURS" 2>&1 | tee "$RUN_DIR/train.log"
CODE=${PIPESTATUS[0]}
set -e
docker rm -f "harness-$TAG-${TASK_ID:0:8}" >/dev/null 2>&1 || true
END=$(date +%s)
OUT=$RUN_DIR/checkpoints/$TASK_ID/$REPO_NAME
echo "$(date -u +%FT%TZ) end exit=$CODE wall=$(( (END - START) / 60 ))min output=$OUT" | tee -a "$RUN_DIR/run.txt"
[ -f "$OUT/config.json" ] || { echo "NO MODEL in $OUT — the run produced no submission"; exit 1; }
echo "next: python3 $HERE/upload_model.py $OUT <your-hf-user>/$REPO_NAME"
