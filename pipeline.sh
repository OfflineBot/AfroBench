#!/bin/bash
# One SFT round + evaluation in one go:
#   ./pipeline.sh <model> <fresh|full> <n_gpus> ["<group>" "<board name>"]
#   e.g.  nohup ./pipeline.sh 0.8B full 8 "Afri0.8B" "AfriqueQwen3.5 0.8B SFT ({r})" &> ~/pipeline_0.8B.log &
#
#   group + board name (optional, both or none): after the eval the scores are
#   submitted to afro.offlinebot.app (results/lite/eval/upload.py) and wait in the
#   Approve tab. {r} in the board name is replaced by the SFT round (1, 2, ...).
#
# 1. waits until no other training/eval is running (no lm_eval / train_sft process)
# 2. ./sft.sh <model> <mode> <n_gpus>         (full = continue if the _sft model exists)
# 3. ./raw_bench.sh <model>_sft raw_offline <n_gpus>
# 4. copies the results to results/lite/eval/<name>_r<round>.json and prints the scores
# 5. submits them to the website (only if group + board name are given)
#
# Delayed start: DELAY=4h nohup ./pipeline.sh ...   (sleep before step 1)
# Queue: start several pipelines, they wait for each other (lock) and run one after another.
# Eval batch sizes (on OOM the next one is tried, cached results are kept):
#   0.8B: "64 2 1" (generation with 64, scoring with 2), 4B: "64 32 16 8 4 2 1", 9B: "32 16 8 4 2 1"
# 4B/9B: training with QLoRA on all GPUs, eval with GPUS/2 (4B) or GPUS/4 (9B) processes

cd "$(dirname "$0")"
source models.sh
source .venv/bin/activate

USAGE="usage: $0 <$MODEL_NAMES> <fresh|full> <n_gpus> [\"<group>\" \"<board name, {r} = round>\"]"
MODEL=$1; MODE=$2; GPUS=$3; GROUP=$4; BOARD_NAME=$5
model_id "$MODEL" > /dev/null || { echo "$USAGE"; exit 1; }
case "$MODE" in fresh|full) ;; *) echo "mode must be fresh or full"; echo "$USAGE"; exit 1 ;; esac
[[ "$GPUS" =~ ^[0-9]+$ ]] || { echo "n_gpus must be a number"; echo "$USAGE"; exit 1; }
if [ $# -gt 5 ]; then echo "too many arguments - put group and board name in quotes"; echo "$USAGE"; exit 1; fi
if [ -n "$GROUP" ] && [ -z "$BOARD_NAME" ]; then echo "group given but no board name"; echo "$USAGE"; exit 1; fi
if [ -n "$GROUP" ]; then
	echo "[pipeline] will submit to the website: group \"$GROUP\", name \"$BOARD_NAME\""
else
	echo "[pipeline] no group/name given -> results are NOT submitted to the website"
fi
# eval: small models = one process per GPU; 4B = one process per 2 GPUs, 9B = per 4 GPUs
# (model split over the GPUs of a process via parallelize, see raw_bench.sh)
case "$MODEL" in
	*4B*) EVAL_PROCS=$((GPUS / 2)); DEF_BATCHES="64 32 16 8 4 2 1" ;;
	*9B*) EVAL_PROCS=$((GPUS / 4)); DEF_BATCHES="32 16 8 4 2 1" ;;
	*)    EVAL_PROCS=$GPUS;         DEF_BATCHES="64 2 1" ;;
esac
[ "$EVAL_PROCS" -ge 1 ] || EVAL_PROCS=1
export BATCHES=${BATCHES:-$DEF_BATCHES}
echo "[pipeline] train on $GPUS GPUs, eval with $EVAL_PROCS processes, eval batches: $BATCHES"

notify() {
	curl -sG "https://offlinebot.app/api/notify-me" \
		--data-urlencode "user=offlinebot" \
		--data-urlencode "title=Bizon-Pipeline" \
		--data-urlencode "message=$1"
	echo
}

if [ -n "$DELAY" ]; then echo "[pipeline] $(date '+%F %T') sleeping $DELAY"; sleep "$DELAY"; fi

# queue: only one pipeline at a time - start several and they run one after another
exec 9> /tmp/afrobench_pipeline.lock
if ! flock -n 9; then
	echo "[pipeline] $(date '+%F %T') another pipeline is running - queued"
	flock 9
fi

while pgrep -f "lm_eval|train_sft.py" > /dev/null; do
	echo "[pipeline] $(date '+%F %T') other training/eval still running - waiting"
	sleep 300
done

echo "[pipeline] $(date '+%F %T') start: $MODEL $MODE on $GPUS GPUs"
./sft.sh "$MODEL" "$MODE" "$GPUS" || { notify "$MODEL: training failed - stopped"; exit 1; }

./raw_bench.sh "${MODEL}_sft" raw_offline "$EVAL_PROCS" || { notify "$MODEL: eval failed - stopped"; exit 1; }

DIR=$(sft_dir "$MODEL"); NAME=$(basename "$DIR")
ROUND=$(grep -o '"rounds": [0-9]*' "$DIR/sft_info.json" | grep -o '[0-9]*$')
RES=$(ls -t results/lite/"$NAME"/*/results_*.json | head -1)
DEST="results/lite/eval/${NAME}_r${ROUND}.json"
cp "$RES" "$DEST"
echo "[pipeline] results: $DEST"
python3 results/lite/eval/script.py "$DEST" | tee /tmp/pipeline_score.txt
OVERALL=$(grep -A1 "OVERALL" /tmp/pipeline_score.txt | grep -o '[0-9.]*' | head -1)
notify "$NAME round $ROUND done - overall $OVERALL"

if [ -n "$GROUP" ]; then
	SUBMIT_NAME=${BOARD_NAME//\{r\}/$ROUND}
	if python3 results/lite/eval/upload.py "$DEST" --group "$GROUP" --model "$SUBMIT_NAME" \
			--note "pipeline: $MODEL $MODE, SFT round $ROUND"; then
		notify "submitted \"$SUBMIT_NAME\" - approve it on the website"
	else
		notify "upload of \"$SUBMIT_NAME\" failed - see log"
	fi
fi
