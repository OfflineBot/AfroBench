#!/bin/bash
# Shared model list for raw_bench.sh and sft.sh
# model_id <short name>  ->  prints the HuggingFace ID (exit 1 if unknown)

MODEL_NAMES="0.8B|0.8B_plain|4B|4B_plain|9B|9B_plain"

model_id() {
	case "$1" in
		0.8B) echo "McGill-NLP/AfriqueQwen3.5-0.8B-50Langs" ;;
		0.8B_plain) echo "Qwen/Qwen3.5-0.8B" ;;
		4B) echo "McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1" ;;
		4B_plain) echo "Qwen/Qwen3.5-4B" ;;
		9B) echo "McGill-NLP/AfriqueQwen3.5-9B-50Langs-Instruct-v1" ;;
		9B_plain) echo "Qwen/Qwen3.5-9B" ;;
		*) return 1 ;;
	esac
}

# Folder of the fine-tuned model, e.g. sft_models/Qwen3.5-0.8B_sft
sft_dir() {
	local id
	id=$(model_id "$1") || return 1
	echo "sft_models/$(basename "$id")_sft"
}
