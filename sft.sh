#!/bin/bash
# SFT for topic (sib) + intent (injongointent)
#
#   ./sft.sh <model> <dry|smoke|fresh|full> [n_gpus] [extra train_sft.py args]
#
#   model: 0.8B | 0.8B_plain | 4B | 4B_plain | 9B | 9B_plain   (same names as raw_bench.sh)
#
#   dry    -> build the data and print examples only, no training
#   smoke  -> quick test (few docs, 10 steps) into sft_models/smoke_test (always from the base model)
#   fresh  -> real training from the BASE model into sft_models/<model name>_sft
#             (an existing folder is replaced, the old one is kept as <folder>.prev)
#   full   -> real training into sft_models/<model name>_sft
#             if that folder already exists, training CONTINUES from it (next round).
#             The previous round is kept as <folder>.prev
#
# Examples:
#   ./sft.sh 0.8B_plain fresh 8              -> sft_models/Qwen3.5-0.8B_sft (from the base model)
#   ./sft.sh 0.8B full --epochs 1 --lr 5e-6  -> sft_models/AfriqueQwen3.5-0.8B-50Langs_sft
#   ./sft.sh 0.8B_plain full 4               -> DDP on 4 GPUs (torchrun)
#   ./raw_bench.sh 0.8B_plain_sft raw        -> evaluate it
#
# n_gpus: default 1. Multi-GPU always runs as DDP (one process per GPU) - plain multi-GPU
# DataParallel crashes in the Triton kernels of Qwen3.5 (autotuner is not thread-safe).
# Which GPUs: CUDA_VISIBLE_DEVICES=2,3 ./sft.sh 0.8B_plain full 2
# The effective batch stays 32 (grad_accum is adjusted automatically).

cd "$(dirname "$0")"
source models.sh
source .venv/bin/activate

usage() { echo "usage: $0 <$MODEL_NAMES> <dry|smoke|fresh|full> [n_gpus] [extra train_sft.py args]"; exit 1; }

BASE_ID=$(model_id "$1") || usage
MODE="$2"
SFT_KEY="$1"
shift 2 || usage

GPUS=1
if [[ "$1" =~ ^[0-9]+$ ]]; then GPUS="$1"; shift; fi

case "$MODE" in
	dry)
		START="$BASE_ID"; OUT="sft_models/dry_run"; EXTRA="--dry_run" ;;
	smoke)
		START="$BASE_ID"; OUT="sft_models/smoke_test"; EXTRA="--limit 20 --max_steps 10"
		rm -rf "$OUT" "$OUT.prev" ;;
	fresh)
		OUT=$(sft_dir "$SFT_KEY")
		START="$BASE_ID"; echo ">> fresh training from $BASE_ID -> $OUT"
		[ -d "$OUT" ] && echo ">> existing $OUT will be moved to $OUT.prev at the end"
		EXTRA="" ;;
	full)
		OUT=$(sft_dir "$SFT_KEY")
		if [ -d "$OUT" ]; then
			START="$OUT"
			echo ">> $OUT exists -> CONTINUING training on it (round $(( $(grep -o '"rounds": [0-9]*' "$OUT/sft_info.json" | grep -o '[0-9]*$') + 1 )))"
			echo ">> (use 'fresh' to start again from the base model) - starting in 10 s, Ctrl+C to abort"
			sleep 10
		else
			START="$BASE_ID"; echo ">> new training from $BASE_ID -> $OUT"
		fi
		EXTRA="" ;;
	*) usage ;;
esac

mkdir -p sft_models
if [ "$GPUS" -gt 1 ] && [ "$MODE" != "dry" ]; then
	LAUNCH="torchrun --standalone --nproc_per_node $GPUS"
else
	LAUNCH="python"
	# exactly one GPU visible, otherwise the HF Trainer falls back to DataParallel
	if [ -z "$CUDA_VISIBLE_DEVICES" ]; then export CUDA_VISIBLE_DEVICES=0; fi
	export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
fi
echo ">> GPUs: $GPUS (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}) -> $LAUNCH"

# 4B / 9B do not fit on one 11 GB card with plain LoRA -> QLoRA (4-bit base, fp16)
case "$SFT_KEY" in
	*4B*|*9B*) QLORA="--qlora"; echo ">> $SFT_KEY: QLoRA (4-bit base)" ;;
	*) QLORA="" ;;
esac

$LAUNCH train_sft.py --model "$START" --out "$OUT" $QLORA $EXTRA "$@"
RC=$?

# raw_bench caches the model answers per model name (results/cache/<name>_rank<r>.db)
# -> after training the old answers would be reused, so delete them
rm -f "results/cache/$(basename "$OUT")"_rank*.db

if [ "$MODE" != "dry" ]; then
	if [ $RC -eq 0 ]; then STATUS="SFT done: $OUT"; else STATUS="SFT failed: $OUT"; fi
	curl -sG "https://offlinebot.app/api/notify-me" \
		--data-urlencode "user=offlinebot" \
		--data-urlencode "title=Bizon-Server" \
		--data-urlencode "message=$STATUS"
fi
exit $RC
