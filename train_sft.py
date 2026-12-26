#!/usr/bin/env python3
"""
SFT (benchmark tuning) for AfroBench-Lite tasks, starting with topic (sib) and intent (injongointent).

Training examples are built directly from the lm-evaluation-harness task configs, so prompt,
label and tokenisation are exactly what raw_bench.sh evaluates later:
    prompt = task.doc_to_text(doc)            (0-shot, no chat template)
    answer = target_delimiter + correct label  (e.g. " sports")
Loss is computed on the answer (+ EOS) only.

Only non-test splits are used (train + validation by default). In addition, every training text
that also appears in the task's test split is dropped (leak protection).

Normally started via sft.sh. Continuing training: if --model is a folder written by this
script (contains sft_info.json), its round history is carried over and each round gets its own
seed (= different prompt templates per document).
Saving: first to <out>.tmp, then the old <out> becomes <out>.prev and .tmp becomes <out>.
"""
import argparse
import json
import os
import random
import re
import shutil
from collections import Counter, defaultdict

import torch

# multi-GPU: started via torchrun (DDP, one process per GPU). Only rank 0 logs and saves.
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))
IS_MAIN = int(os.environ.get("RANK", 0)) == 0


def log(*a, **k):
    if IS_MAIN:
        print(*a, **k, flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--tasks", nargs="+", default=["sib_tasks", "injongointent_tasks"],
                   help="lm_eval tasks/tags/groups whose train data is used")
    p.add_argument("--splits", nargs="+", default=["train", "validation"],
                   help="splits used for training (the test split is always excluded)")
    p.add_argument("--prompt_mode", choices=["random", "all"], default="random",
                   help="random: one of the 5 prompt templates per document; all: every template (5x data)")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--global_batch", type=int, default=32,
                   help="effective batch size (batch_size x grad_accum x n_gpus), grad_accum is derived from it")
    p.add_argument("--grad_accum", type=int, default=None, help="optional: set explicitly instead of --global_batch")
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--max_len", type=int, default=1024)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--limit", type=int, default=None, help="max docs per task and split (for smoke tests)")
    p.add_argument("--no_grad_ckpt", action="store_true", help="disable gradient checkpointing (faster, more VRAM)")
    p.add_argument("--seed", type=int, default=None, help="default: 42 + number of earlier rounds")
    p.add_argument("--bf16_weights", action="store_true",
                   help="keep weights in bf16 (less VRAM, e.g. for 4B/9B). Default: fp32 weights + bf16 autocast")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------- data from the harness
def leaf_tasks(d):
    from lm_eval.api.task import Task
    for v in d.values():
        if isinstance(v, dict):
            yield from leaf_tasks(v)
        elif isinstance(v, Task):
            yield v


def build_examples(args):
    from lm_eval.tasks import TaskManager

    tm = TaskManager()
    tasks = list(leaf_tasks(tm.load_task_or_group(args.tasks)))
    log(f"[data] {len(tasks)} harness tasks loaded")

    # key (task without _prompt_N, split, doc index) -> candidates from the various prompt templates
    groups = defaultdict(list)
    stats = Counter()
    test_texts_cache = {}

    for task in tasks:
        name = task.config.task
        m = re.match(r"^(.*)_prompt_(\d+)$", name)
        base = m.group(1) if m else name
        test_split = task.config.test_split or "test"
        ds = task.dataset

        # leak protection: texts from the test split
        cache_key = (task.config.dataset_path, task.config.dataset_name)
        if cache_key not in test_texts_cache:
            test_texts_cache[cache_key] = (
                {str(x).strip() for x in ds[test_split]["text"]} if test_split in ds else set()
            )
        test_texts = test_texts_cache[cache_key]

        for split in args.splits:
            if split == test_split or split not in ds:
                continue
            docs = ds[split]
            if task.config.process_docs is not None:
                docs = task.config.process_docs(docs)
            for i, doc in enumerate(docs):
                if args.limit is not None and i >= args.limit:
                    break
                if str(doc.get("text", "")).strip() in test_texts:
                    stats["dropped_in_test"] += 1
                    continue
                ctx = task.doc_to_text(doc)
                choices = task.doc_to_choice(doc)
                tgt = task.doc_to_target(doc)
                label = choices[tgt] if isinstance(tgt, int) else str(tgt)
                if label not in choices:
                    stats["dropped_bad_label"] += 1
                    continue
                cont = task.config.target_delimiter + label
                groups[(base, split, i)].append((ctx, cont))

    rng = random.Random(args.seed)
    examples = []
    for key, cands in groups.items():
        picked = cands if args.prompt_mode == "all" else [rng.choice(cands)]
        for ctx, cont in picked:
            examples.append({"family": key[0].split("_")[0], "ctx": ctx, "cont": cont})
            stats[f"family:{key[0].split('_')[0]}"] += 1

    log(f"[data] {len(examples)} training examples, stats: {dict(stats)}")
    return examples, dict(stats)


# ---------------------------------------------------------------- tokenisation (like lm_eval HFLM._encode_pair)
def encode(tok, ctx, cont, max_len):
    n_spaces = len(ctx) - len(ctx.rstrip())
    if n_spaces > 0:
        cont = ctx[-n_spaces:] + cont
        ctx = ctx[:-n_spaces]
    whole = tok(ctx + cont, add_special_tokens=False)["input_ids"]
    ctx_ids = tok(ctx, add_special_tokens=False)["input_ids"]
    cont_ids = whole[len(ctx_ids):]
    if not cont_ids:
        return None
    input_ids = ctx_ids + cont_ids + [tok.eos_token_id]
    labels = [-100] * len(ctx_ids) + cont_ids + [tok.eos_token_id]
    if len(input_ids) > max_len:
        return None
    return {"input_ids": input_ids, "labels": labels}


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids, labels, mask = [], [], []
        for b in batch:
            pad = n - len(b["input_ids"])
            ids.append(b["input_ids"] + [self.pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
            mask.append([1] * len(b["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(mask),
        }


def main():
    args = parse_args()

    # earlier rounds (when continuing from an SFT folder)
    history = []
    info_path = os.path.join(args.model, "sft_info.json")
    if os.path.isfile(info_path):
        with open(info_path) as f:
            history = json.load(f).get("history", [])
        log(f"[round] continuing from {args.model}, previous rounds: {len(history)}")
    if args.seed is None:
        args.seed = 42 + len(history)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    examples, stats = build_examples(args)
    data = [e for e in (encode(tok, x["ctx"], x["cont"], args.max_len) for x in examples) if e]
    log(f"[data] {len(data)} tokenised (dropped >max_len: {len(examples) - len(data)})")

    for x in random.sample(examples, min(3, len(examples))):
        log("-" * 60, f"\n[{x['family']}] PROMPT:\n{x['ctx']!r}\nANSWER: {x['cont']!r}")
    log("-" * 60)
    if args.dry_run:
        return

    if args.grad_accum is None:
        args.grad_accum = max(1, args.global_batch // (args.batch_size * WORLD_SIZE))
    log(f"[train] GPUs: {WORLD_SIZE}, batch/GPU: {args.batch_size}, grad_accum: {args.grad_accum}, "
        f"effective batch: {args.batch_size * args.grad_accum * WORLD_SIZE}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if args.bf16_weights else torch.float32)
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    targs = TrainingArguments(
        output_dir=args.out + ".trainer_tmp",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        weight_decay=0.0,
        bf16=True,
        logging_steps=20,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=2,
        seed=args.seed,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=data, data_collator=Collator(tok.pad_token_id))
    trainer.train()
    if not trainer.is_world_process_zero():
        return

    # save in bf16, first to .tmp (the old folder may still be in use as the source)
    model.config.use_cache = True
    model = model.to(torch.bfloat16)
    tmp, prev = args.out + ".tmp", args.out + ".prev"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    history.append({"round": len(history) + 1, "started_from": args.model, "args": vars(args),
                    "n_train": len(data), "stats": stats,
                    "final_loss": trainer.state.log_history[-1].get("train_loss")})
    with open(os.path.join(tmp, "sft_info.json"), "w") as f:
        json.dump({"base_model": history[0]["started_from"], "rounds": len(history),
                   "history": history}, f, indent=2)

    if os.path.isdir(args.out):
        shutil.rmtree(prev, ignore_errors=True)
        os.rename(args.out, prev)
    os.rename(tmp, args.out)
    shutil.rmtree(args.out + ".trainer_tmp", ignore_errors=True)
    log(f"[done] round {len(history)} saved to: {args.out}")


if __name__ == "__main__":
    main()
