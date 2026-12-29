#!/bin/bash
# One SFT round + evaluation in one go:
#   ./pipeline.sh <model> [fresh|full] [n_gpus]
#   e.g.  nohup ./pipeline.sh 0.8B full 8 &> ~/pipeline_0.8B.log &
#
# 1. waits until no other training/eval is running (no lm_eval / train_sft process)
# 2. ./sft.sh <model> <mode> <n_gpus>         (full = continue if the _sft model exists)
# 3. ./raw_bench.sh <model>_sft raw_offline <n_gpus>
# 4. copies the results to results/lite/eval/<name>_r<round>.json and prints the scores
#
# Delayed start: DELAY=4h nohup ./pipeline.sh ...   (sleep before step 1)
# Eval batch sizes: BATCHES="64 4 2" (default) - generation with 64, scoring small

cd "$(dirname "$0")"
source models.sh
source .venv/bin/activate

MODEL=$1; MODE=${2:-full}; GPUS=${3:-8}
model_id "$MODEL" > /dev/null || { echo "usage: $0 <$MODEL_NAMES> [fresh|full] [n_gpus]"; exit 1; }
case "$MODE" in fresh|full) ;; *) echo "mode must be fresh or full"; exit 1 ;; esac
export BATCHES=${BATCHES:-"64 4 2"}

notify() {
	curl -sG "https://offlinebot.app/api/notify-me" \
		--data-urlencode "user=offlinebot" \
		--data-urlencode "title=Bizon-Pipeline" \
		--data-urlencode "message=$1"
	echo
}

if [ -n "$DELAY" ]; then echo "[pipeline] $(date '+%F %T') sleeping $DELAY"; sleep "$DELAY"; fi

while pgrep -f "lm_eval|train_sft.py" > /dev/null; do
	echo "[pipeline] $(date '+%F %T') other training/eval still running - waiting"
	sleep 300
done

echo "[pipeline] $(date '+%F %T') start: $MODEL $MODE on $GPUS GPUs"
./sft.sh "$MODEL" "$MODE" "$GPUS" || { notify "$MODEL: training failed - stopped"; exit 1; }

./raw_bench.sh "${MODEL}_sft" raw_offline "$GPUS" || { notify "$MODEL: eval failed - stopped"; exit 1; }

DIR=$(sft_dir "$MODEL"); NAME=$(basename "$DIR")
ROUND=$(grep -o '"rounds": [0-9]*' "$DIR/sft_info.json" | grep -o '[0-9]*$')
RES=$(ls -t results/lite/"$NAME"/*/results_*.json | head -1)
DEST="results/lite/eval/${NAME}_r${ROUND}.json"
cp "$RES" "$DEST"
echo "[pipeline] results: $DEST"
python3 results/lite/eval/script.py "$DEST" | tee /tmp/pipeline_score.txt
OVERALL=$(grep -A1 "OVERALL" /tmp/pipeline_score.txt | grep -o '[0-9.]*' | head -1)
notify "$NAME round $ROUND done - overall $OVERALL"
