#!/usr/bin/env python3
"""
SFT (benchmark tuning) for AfroBench-Lite: focus on topic (sib) and intent (injongointent),
with "replay" examples of the other Lite tasks so the model does not forget them.

Why replay: round 1 (focus tasks only, strong settings) made the model answer EVERY prompt
with a label ("science science science ...") -> translation and math collapsed.

Training examples are built directly from the lm-evaluation-harness task configs, so the prompts
are exactly what raw_bench.sh evaluates later (0-shot, no chat template):
  multiple choice : prompt + target_delimiter + correct label   (tokenised like lm_eval loglikelihood)
  generation      : prompt + reference answer                    (tokenised like lm_eval generation)
Loss is computed on the answer (+ EOS) only.

Only non-test splits are used (train / validation / dev). In addition, every training document
whose prompt also appears in the task's test split is dropped (leak protection).
belebele has no non-test split and is therefore not in the replay set.

Normally started via sft.sh. Continuing training: if --model is a folder written by this
script (contains sft_info.json), its round history is carried over and each round gets its own
seed. Saving: first to <out>.tmp, then the old <out> becomes <out>.prev and .tmp becomes <out>.
"""
import argparse
import json
import os
import random
import re
import shutil
from collections import Counter, defaultdict

import torch

SCRIPT_VERSION = "replay-v5-qlora"

# multi-GPU: started via torchrun (DDP, one process per GPU). Only rank 0 logs and saves.
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))
IS_MAIN = int(os.environ.get("RANK", 0)) == 0
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))


def log(*a, **k):
    if IS_MAIN:
        print(*a, **k, flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--tasks", nargs="+", default=["sib_tasks", "injongointent_tasks"],
                   help="focus tasks: all their non-test data is used")
    p.add_argument("--replay_tasks", nargs="+",
                   default=["african_flores_tasks", "afrixnli_tasks", "afrimmlu_tasks", "afrimgsm_cot_tasks"],
                   help="other Lite tasks mixed in so the model keeps those abilities")
    p.add_argument("--replay_frac", type=float, default=0.5,
                   help="replay examples = this x number of focus examples, spread evenly over the "
                        "replay task families (0 = no replay)")
    p.add_argument("--splits", nargs="+", default=["train", "validation", "dev"],
                   help="splits used for training (the test split is always excluded)")
    p.add_argument("--prompt_mode", choices=["random", "all"], default="random",
                   help="random: one of the 5 prompt templates per document; all: every template (5x data)")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--lr", type=float, default=None, help="default: 5e-5 with LoRA, 1e-5 with --full")
    p.add_argument("--batch_size", type=int, default=2,
                   help="per GPU; 2 because translation/math answers are long (logits over 248k vocab)")
    p.add_argument("--global_batch", type=int, default=32,
                   help="effective batch size (batch_size x grad_accum x n_gpus), grad_accum is derived from it")
    p.add_argument("--grad_accum", type=int, default=None, help="optional: set explicitly instead of --global_batch")
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--max_len", type=int, default=1024)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--limit", type=int, default=None, help="max docs per task and split (for smoke tests)")
    p.add_argument("--no_grad_ckpt", action="store_true", help="disable gradient checkpointing (faster, more VRAM)")
    p.add_argument("--seed", type=int, default=None, help="default: 42 + number of earlier rounds")
    p.add_argument("--full", action="store_true",
                   help="full fine-tune instead of LoRA (fp32 weights + Adam: ~13 GB for 0.8B, needs >=24 GB GPUs)")
    p.add_argument("--qlora", action="store_true",
                   help="LoRA on a 4-bit (nf4) base with fp16 compute: 4B/9B fit on one 11 GB card. "
                        "At the end the adapter is merged into the full-precision base (CPU).")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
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


def collect(tasks, args, stats):
    """All usable (non-test) training candidates of the given harness tasks.
    Returns {(task without _prompt_N, split, doc index): [example per prompt template]}"""
    groups = defaultdict(list)
    for task in tasks:
        name = task.config.task
        m = re.match(r"^(.*)_prompt_(\d+)$", name)
        base = m.group(1) if m else name
        test_split = task.config.test_split or "test"
        ds = task.dataset
        gen = task.config.output_type == "generate_until"

        # leak protection: prompts of the test split of exactly this task
        test_prompts = set()
        if test_split in ds:
            test_docs = ds[test_split]
            if task.config.process_docs is not None:
                test_docs = task.config.process_docs(test_docs)
            test_prompts = {task.doc_to_text(d) for d in test_docs}

        for split in args.splits:
            if split == test_split or split not in ds:
                continue
            docs = ds[split]
            if task.config.process_docs is not None:
                docs = task.config.process_docs(docs)
            for i, doc in enumerate(docs):
                if args.limit is not None and i >= args.limit:
                    break
                ctx = task.doc_to_text(doc)
                if ctx in test_prompts:
                    stats["dropped_in_test"] += 1
                    continue
                tgt = task.doc_to_target(doc)
                if gen:
                    answer = str(tgt).strip()
                    if not answer:
                        stats["dropped_empty_answer"] += 1
                        continue
                    # prompt ends with a space (flores "Hausa: ") -> answer follows directly,
                    # otherwise (afrimgsm "...Answer:") with the delimiter, like lm_eval few-shot
                    if not ctx[-1:].isspace():
                        answer = task.config.target_delimiter + answer
                else:
                    choices = task.doc_to_choice(doc)
                    label = choices[tgt] if isinstance(tgt, int) else str(tgt)
                    if label not in choices:
                        stats["dropped_bad_label"] += 1
                        continue
                    answer = task.config.target_delimiter + label
                groups[(base, split, i)].append({"family": base.split("_")[0], "ctx": ctx,
                                                 "cont": answer, "gen": gen})
    return groups


def build_examples(args):
    from lm_eval.tasks import TaskManager

    tm = TaskManager()
    stats = Counter()
    rng = random.Random(args.seed)

    def pick(groups):
        out = []
        for cands in groups.values():
            out.extend(cands if args.prompt_mode == "all" else [rng.choice(cands)])
        return out

    # focus tasks: everything
    focus_tasks = list(leaf_tasks(tm.load_task_or_group(args.tasks)))
    log(f"[data] focus: {len(focus_tasks)} harness tasks")
    examples = pick(collect(focus_tasks, args, stats))
    n_focus = len(examples)

    # replay tasks: a sample, spread evenly over the families (flores, afrixnli, ...)
    if args.replay_frac > 0 and args.replay_tasks:
        replay_tasks = list(leaf_tasks(tm.load_task_or_group(args.replay_tasks)))
        log(f"[data] replay: {len(replay_tasks)} harness tasks")
        by_family = defaultdict(list)
        for ex in pick(collect(replay_tasks, args, stats)):
            by_family[ex["family"]].append(ex)
        budget = int(args.replay_frac * n_focus)
        # small families first, their unused budget goes to the others
        for k, (fam, exs) in enumerate(sorted(by_family.items(), key=lambda kv: len(kv[1]))):
            quota = budget // (len(by_family) - k)
            take = rng.sample(exs, min(quota, len(exs)))
            budget -= len(take)
            examples.extend(take)
            stats[f"replay_available:{fam}"] = len(exs)

    for ex in examples:
        stats[f"family:{ex['family']}"] += 1
    log(f"[data] {len(examples)} training examples ({n_focus} focus), stats: {dict(stats)}")
    return examples, dict(stats)


# ---------------------------------------------------------------- tokenisation like lm_eval
def encode(tok, ctx, cont, gen, max_len):
    if gen:
        # generation: lm_eval feeds the prompt as-is and the model continues -> tokenise separately
        ctx_ids = tok(ctx, add_special_tokens=False)["input_ids"]
        cont_ids = tok(cont, add_special_tokens=False)["input_ids"]
    else:
        # multiple choice: like HFLM._encode_pair (trailing whitespace moves into the continuation)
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
    """Pads to the right. To save memory, logits are only computed at the positions that predict
    an answer token (logits_to_keep): Qwen's vocabulary (~248k) would otherwise need GBs for the logits.
    labels are returned already aligned to those positions, with a leading -100 column
    (so the Trainer's token count is the same with and without label shifting)."""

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
        labels = torch.tensor(labels)
        tgt = labels[:, 1:]                                         # token p+1 is predicted at position p
        keep = (tgt != -100).any(0).nonzero().squeeze(1)            # positions with loss in any example
        kept_labels = torch.cat([torch.full((len(batch), 1), -100), tgt[:, keep]], dim=1)
        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.tensor(mask),
            "logits_to_keep": keep,
            "labels": kept_labels,
        }


def answer_loss(outputs, labels, num_items_in_batch=None):
    """Cross-entropy on the kept positions (see Collator), normalised like the HF default loss."""
    logits = outputs.logits.float()
    tgt = labels[:, 1:].to(logits.device)
    if logits.shape[1] != tgt.shape[1]:
        raise RuntimeError(f"logits_to_keep was not applied by the model: logits {tuple(logits.shape)}, "
                           f"labels {tuple(tgt.shape)}")
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="sum")
    n = num_items_in_batch if num_items_in_batch is not None else (tgt != -100).sum()
    return loss / n


def main():
    args = parse_args()
    log(f"[version] train_sft.py {SCRIPT_VERSION}")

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
    data = [e for e in (encode(tok, x["ctx"], x["cont"], x["gen"], args.max_len) for x in examples) if e]
    log(f"[data] {len(data)} tokenised (dropped >max_len: {len(examples) - len(data)})")

    shown = {}
    for x in random.sample(examples, len(examples)):
        shown.setdefault(x["family"], x)
    for x in shown.values():   # one example per family
        log("-" * 60, f"\n[{x['family']}] PROMPT:\n{x['ctx'][-400:]!r}\nANSWER: {x['cont'][:300]!r}")
    log("-" * 60)
    if args.dry_run:
        return

    if args.grad_accum is None:
        args.grad_accum = max(1, args.global_batch // (args.batch_size * WORLD_SIZE))
    log(f"[train] GPUs: {WORLD_SIZE}, batch/GPU: {args.batch_size}, grad_accum: {args.grad_accum}, "
        f"effective batch: {args.batch_size * args.grad_accum * WORLD_SIZE}")

    if args.full and args.qlora:
        raise SystemExit("--full and --qlora exclude each other")
    if args.lr is None:
        args.lr = 1e-5 if args.full else 5e-5
    mode = "full fine-tune" if args.full else f"{'QLoRA (4-bit base, fp16)' if args.qlora else 'LoRA'} r={args.lora_r}"
    log(f"[train] mode: {mode}, lr: {args.lr}")

    # full: fp32 weights + bf16 autocast (bf16 weights would swallow small updates)
    # LoRA: base frozen in bf16, adapters in fp32
    # QLoRA: linear layers of the base in 4 bit (nf4), rest fp16, adapters fp32, fp16 autocast
    #        (the 2080 Ti has no native bf16). Each DDP process holds its own copy on its own GPU.
    if args.qlora:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            raise SystemExit("bitsandbytes is missing: source .venv/bin/activate && uv pip install bitsandbytes")
        from transformers import BitsAndBytesConfig
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float16, device_map={"": LOCAL_RANK},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True))
        # no peft.prepare_model_for_kbit_training: it casts the (huge, 248k vocab) embedding
        # to fp32 -> several GB. Frozen fp16 + gradient checkpointing is enough.
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float32 if args.full else torch.bfloat16)
    model.config.use_cache = False
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if not args.full:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError:
            raise SystemExit("peft is missing: source .venv/bin/activate && uv pip install peft")
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
            target_modules="all-linear", task_type="CAUSAL_LM"))
        if args.qlora:   # GradScaler needs fp32 trainable params
            for p_ in model.parameters():
                if p_.requires_grad:
                    p_.data = p_.data.float()
        if IS_MAIN:
            model.print_trainable_parameters()
            if torch.cuda.is_available():
                log(f"[train] GPU memory after loading: {torch.cuda.memory_allocated(LOCAL_RANK) / 2**30:.2f} GiB")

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
        bf16=not args.qlora,
        fp16=args.qlora,
        logging_steps=20,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=2,
        ddp_find_unused_parameters=False,
        seed=args.seed,
    )
    class AnswerTrainer(Trainer):
        # compute the loss ourselves: labels never go to the model (otherwise HF computes full logits)
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = answer_loss(outputs, labels, num_items_in_batch)
            return (loss, outputs) if return_outputs else loss

    trainer = AnswerTrainer(model=model, args=targs, train_dataset=data,
                      data_collator=Collator(tok.pad_token_id), compute_loss_func=answer_loss)
    trainer.train()
    if not trainer.is_world_process_zero():
        return

    # LoRA: merge adapters into the weights -> normal HF model for lm_eval
    if args.qlora:
        # merging into the 4-bit weights would be lossy: save the adapter, reload the base in
        # full precision on the CPU and merge there
        from peft import PeftModel
        adapter_dir = args.out + ".adapter"
        shutil.rmtree(adapter_dir, ignore_errors=True)
        model.save_pretrained(adapter_dir)
        log("[save] merging the adapter into the full-precision base (CPU) ...")
        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cpu")
        model = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    elif not args.full:
        model = model.merge_and_unload()
    # save in bf16, first to .tmp (the old folder may still be in use as the source)
    model.config.use_cache = True
    model = model.to(torch.bfloat16)
    tmp, prev = args.out + ".tmp", args.out + ".prev"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    history.append({"round": len(history) + 1, "started_from": args.model, "args": vars(args),
                    "n_train": len(data), "stats": stats,
                    "final_loss": trainer.state.log_history[-1].get("train_loss"),
                    "loss_curve": [{"step": h["step"], "epoch": round(h.get("epoch", 0), 3), "loss": h["loss"],
                                    "lr": h.get("learning_rate")}
                                   for h in trainer.state.log_history if "loss" in h]})
    with open(os.path.join(tmp, "sft_info.json"), "w") as f:
        json.dump({"base_model": history[0]["started_from"], "rounds": len(history),
                   "history": history}, f, indent=2)

    if os.path.isdir(args.out):
        shutil.rmtree(prev, ignore_errors=True)
        os.rename(args.out, prev)
    os.rename(tmp, args.out)
    shutil.rmtree(args.out + ".trainer_tmp", ignore_errors=True)
    shutil.rmtree(args.out + ".adapter", ignore_errors=True)
    log(f"[done] round {len(history)} saved to: {args.out}")


if __name__ == "__main__":
    main()
