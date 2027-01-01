#!/bin/bash
# Quick test of training + eval for one model (any size), before starting a real pipeline:
#   ./smoke.sh <model> <n_gpus>
#   e.g.  nohup ./smoke.sh 4B 8 &> ~/smoke_4B.log &
#         nohup ./smoke.sh 0.8B 8 &> ~/smoke_0.8B.log &
#
# 1. waits in the same queue as pipeline.sh (never runs next to a training/eval)
# 2. ./sft.sh <model> smoke <n_gpus>    (20 docs per task, 10 steps; 4B/9B automatically QLoRA)
# 3. ./raw_bench.sh sft_smoke smoke_offline <procs>   (2 docs per task, same eval setup as pipeline.sh)
# Writes nothing into sft_models/<model>_sft and nothing to the website.

cd "$(dirname "$0")"
source models.sh
source .venv/bin/activate

USAGE="usage: $0 <$MODEL_NAMES> <n_gpus>"
MODEL=$1; GPUS=$2
model_id "$MODEL" > /dev/null || { echo "$USAGE"; exit 1; }
[[ "$GPUS" =~ ^[0-9]+$ ]] || { echo "n_gpus must be a number"; echo "$USAGE"; exit 1; }

case "$MODEL" in   # same as pipeline.sh
	*4B*) EVAL_PROCS=$((GPUS / 2)); DEF_BATCHES="64 32 16 8 4 2 1" ;;
	*9B*) EVAL_PROCS=$((GPUS / 4)); DEF_BATCHES="32 16 8 4 2 1" ;;
	*)    EVAL_PROCS=$GPUS;         DEF_BATCHES="64 2 1" ;;
esac
[ "$EVAL_PROCS" -ge 1 ] || EVAL_PROCS=1
export BATCHES=${BATCHES:-$DEF_BATCHES}

exec 9> /tmp/afrobench_pipeline.lock
if ! flock -n 9; then
	echo "[smoke] $(date '+%F %T') a pipeline is running - queued"
	flock 9
fi
while pgrep -f "lm_eval|train_sft.py" > /dev/null; do
	echo "[smoke] $(date '+%F %T') other training/eval still running - waiting"
	sleep 300
done

echo "[smoke] $(date '+%F %T') training test: $MODEL on $GPUS GPUs"
./sft.sh "$MODEL" smoke "$GPUS" || { echo "[smoke] TRAINING FAILED"; exit 1; }

# smoke eval has its own cache - remove the old one (it belongs to an older smoke model)
rm -f results/cache/smoke_test_rank*.db
echo "[smoke] $(date '+%F %T') eval test: $EVAL_PROCS processes, batches: $BATCHES"
./raw_bench.sh sft_smoke smoke_offline "$EVAL_PROCS" || { echo "[smoke] EVAL FAILED"; exit 1; }

echo "[smoke] $(date '+%F %T') OK - training and eval work for $MODEL"
