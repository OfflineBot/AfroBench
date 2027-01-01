#!/bin/bash

# batch_size: BATCH=64 MIN_BATCH=8 ./raw_bench.sh ...   (defaults: BATCH=64, MIN_BATCH=8)
#   on CUDA OOM the run is repeated with half the batch (64 -> 32 -> 16 -> 8 ...)
#   until MIN_BATCH; finished requests come from the cache, so nothing is lost.
# or an explicit list: BATCHES="64 4 2" ./raw_bench.sh ...
#   (generation runs fine with 64, the scoring needs a small batch -> skip the
#    useless steps in between)
#   Other errors are not retried (a smaller batch would not help).
#   do NOT use "auto": crashes on this machine (see BIZON_PERFORMANCE_NOTES.md)
# batch_size orientation:
## 0.8B: 64
## 4B: 16 - 1
## 9B: 8?

cd "$(dirname "$0")"
source models.sh

# <model>        -> HuggingFace model (see models.sh)
# <model>_sft    -> fine-tuned model from sft.sh (sft_models/<name>_sft)
# sft_smoke      -> result of ./sft.sh <model> smoke
usage() { echo "Arg 1 requires: $0 <$MODEL_NAMES | <model>_sft | sft_smoke> [smoke|raw|smoke_offline|raw_offline]"; exit 1; }

if [ "$1" == "sft_smoke" ]; then
	ACTIVE="sft_models/smoke_test"
elif [[ "$1" == *_sft ]]; then
	ACTIVE=$(sft_dir "${1%_sft}") || usage
else
	ACTIVE=$(model_id "$1") || usage
fi
if [[ "$ACTIVE" == sft_models/* ]] && [ ! -d "$ACTIVE" ]; then
	echo "$ACTIVE does not exist - train it first with ./sft.sh"; exit 1
fi

case "$2" in
	smoke_offline)
		LIMIT="--limit 8"; OUT="results/smoke_lite/$(basename $ACTIVE)";
		export HF_HUB_OFFLINE=1; export HF_DATASETS_OFFLINE=1; ;;
	smoke) 
		LIMIT="--limit 8"; OUT="results/smoke_lite/$(basename $ACTIVE)"; ;;
	raw_offline) 
		LIMIT=""; 
		OUT="results/lite/$(basename $ACTIVE)"
		export HF_HUB_OFFLINE=1; export HF_DATASETS_OFFLINE=1; ;;
	raw)
		LIMIT=""; 
		OUT="results/lite/$(basename $ACTIVE)" ;;

	*) echo "Arg 2 requires: $0 $1 [smoke|offline]"; exit 1 ;;
esac

if [ "$3" != "" ]; then
	MULTI_TASK="accelerate launch --multi-gpu --num_processes $3 -m "
	# parallelize = split ONE model over several GPUs: only needed for models that
	# do not fit on one card. For small models it only wastes ~1 GB per card
	# (every process opens a CUDA context on every GPU).
	# sft_smoke: look at which base model it was trained from
	SIZE_HINT="$1 $ACTIVE $(grep -o '"base_model": "[^"]*"' "$ACTIVE/sft_info.json" 2>/dev/null)"
	case "$SIZE_HINT" in
		*4B*|*9B*) PARALLEL=",parallelize=True" ;;
		*) PARALLEL="" ;;
	esac
else
	MULTI_TASK=""
	PARALLEL=""
fi

mkdir -p results/cache

notify() {
	curl -sG "https://offlinebot.app/api/notify-me" \
		--data-urlencode "user=offlinebot" \
		--data-urlencode "title=$1" \
		--data-urlencode "message=$2"
	echo
}

if [ -z "$BATCHES" ]; then
	B=${BATCH:-64}; MIN_B=${MIN_BATCH:-8}; BATCHES=""
	while [ $B -ge $MIN_B ] && [ $B -ge 1 ]; do BATCHES="$BATCHES $B"; B=$((B / 2)); done
fi
read -ra BLIST <<< "$BATCHES"
I=0
TRYLOG=$(mktemp /tmp/raw_bench.XXXXXX.log)
trap 'rm -f "$TRYLOG"' EXIT

while true; do
	B=${BLIST[$I]}
	echo "[raw_bench] $(date '+%F %T') start with batch_size $B (plan: ${BLIST[*]})"
	$MULTI_TASK lm_eval \
		--model hf \
		--model_args pretrained=$ACTIVE,dtype=float16$PARALLEL \
		--tasks afrobench_lite \
		--batch_size $B \
		--gen_kwargs do_sample=False \
		--use_cache results/cache/$(basename $ACTIVE) \
		$LIMIT --output_path $OUT 2>&1 | tee "$TRYLOG"
	RC=${PIPESTATUS[0]}

	if [ $RC -eq 0 ]; then
		notify "Bizon-Server" "Eval done: $(basename $ACTIVE) (batch $B)"
		exit 0
	fi
	if ! grep -qE "OutOfMemoryError|CUDA out of memory" "$TRYLOG"; then
		notify "Bizon-Server" "Eval failed (no OOM): $(basename $ACTIVE) batch $B"
		exit $RC
	fi
	I=$((I + 1))
	NEXT=${BLIST[$I]}
	if [ -z "$NEXT" ]; then
		notify "Bizon-Server" "Eval failed: OOM at batch $B, no smaller batch left"
		exit $RC
	fi
	echo "[raw_bench] OOM with batch $B -> retry with $NEXT"
	notify "Bizon-Fail-New-Try-$NEXT" "failed with batch $B; next try with $NEXT"
	sleep 20   # let the crashed processes free the GPUs
done
