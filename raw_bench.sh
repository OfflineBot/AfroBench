#!/bin/bash

# batch_size orientation:
## 0.4B: 64
## 4B: 16 - 1
## 9B: 8?

case "$1" in 
	0.8B) ACTIVE="McGill-NLP/AfriqueQwen3.5-0.8B-50Langs" ;;
	0.8B_plain) ACTIVE="Qwen/Qwen3.5-0.8B" ;;
	4B) ACTIVE="McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1" ;;
	4B_plain) ACTIVE="Qwen/Qwen3.5-4B" ;;
	9B) ACTIVE="McGill-NLP/AfriqueQwen3.5-9B-50Langs-Instruct-v1" ;;
	9B_plain) ACTIVE="Qwen/Qwen3.5-9B" ;;
	*) echo "Arg 1 requires: $0 <0.8B|4B|9B|14B|27B> [smoke|raw|smoke_offline|raw_offline]"; exit 1 ;;
esac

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
	--batch_size 4 \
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
