#!/bin/bash

# batch_size: BATCH=64 ./raw_bench.sh ... (default 1)
#   do NOT use "auto": crashes on this machine (see BIZON_PERFORMANCE_NOTES.md)
# batch_size orientation:
## 0.4B: 64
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
		LIMIT="--limit 2"; OUT="results/smoke_lite/$(basename $ACTIVE)";
		export HF_HUB_OFFLINE=1; export HF_DATASETS_OFFLINE=1; ;;
	smoke) 
		LIMIT="--limit 2"; OUT="results/smoke_lite/$(basename $ACTIVE)"; ;;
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
	PARALLEL=",parallelize=True"
else
	MULTI_TASK=""
	PARALLEL=""
fi

mkdir -p results/cache

$MULTI_TASK lm_eval \
	--model hf \
	--model_args pretrained=$ACTIVE,dtype=float16$PARALLEL \
	--tasks afrobench_lite \
	--batch_size ${BATCH:-1} \
	--gen_kwargs do_sample=False \
	--use_cache results/cache/$(basename $ACTIVE) \
	$LIMIT --output_path $OUT

RC=$?

if [ $RC -eq 0 ]; then
	STATUS="Done"
else
	STATUS="Failed"
fi

curl -sG "https://offlinebot.app/api/notify-me" \
        --data-urlencode "user=offlinebot" \
        --data-urlencode "title=Bizon-Server" \
        --data-urlencode "message=$STATUS"
