# AfroBench on the Bizon: performance findings (2026-12-21)

Read this before you change `raw_bench.sh`, start a 9B run, or touch `results/cache/`.
Everything below was measured or read on this machine on 2026-12-21. Nothing in
`raw_bench.sh`, the lm-eval checkout or `results/` was changed that day.

## Short version

- The 9B run of 2026-12-13 stopped because `--batch_size 4` runs out of GPU memory
  as soon as the scoring phase starts. Batch size 1 works.
- All generated answers of AfriqueQwen 9B are in the cache. Only the scoring phase
  is missing. Keep 4 processes, or the cache is not found.
- Larger batches are not the lever on this hardware: at most 20 % faster.
- `--batch_size auto` crashes on this stack. Do not use it.
- The 9B model needs two cards per copy, so at most 4 of the 8 cards compute at
  any time. That is a memory limit, not a setting.
- A backup of the cache is in `~/AfroBench/cache_backup_2026-12-21` (read-only).

## Machine

- 8 x RTX 2080 Ti, 11 GB each (10.57 GiB usable), 24 CPUs in this container.
- The cards are shared with jobs that run outside this container. `nvidia-smi`
  inside the container shows their memory use too. Check it before every start:
  a 9B run fills every card it uses, so a card that already holds a few GB makes
  either this run or the other job crash.
- If `nvidia-smi` prints `Failed to initialize NVML: Unknown Error`, the container
  has lost its GPUs after a host update. Only a container restart from the host
  fixes it. Tell Mark Schutera, do not try to repair it from inside.

## What the benchmark consists of (afrobench_lite)

750,134 documents in 1,167 tasks.

| Part | Tasks | Documents | Model calls |
|---|---|---|---|
| flores (translation, generation) | 372 | 376,464 | one generation each |
| afrimgsm_cot (generation) | 95 | 23,750 | one generation each |
| injongointent (40 answer choices) | 85 | 54,300 | 2,172,000 scoring requests |
| belebele (choices A to D) | 155 | 139,500 | 558,000 scoring requests |
| sib (7 choices) | 280 | 57,120 | 399,840 scoring requests |
| afrimmlu (4 choices) | 90 | 45,000 | 180,000 scoring requests |
| afrixnli (3 choices) | 90 | 54,000 | 162,000 scoring requests |

Generation: about 400,000 requests. Scoring: about 3.47 million requests, of
which the intent task alone is 63 %. In the 9B run the generation phase ran first
and the scoring phase second.

## Recorded runs (from the result JSON files)

| Model | Settings | Run time |
|---|---|---|
| AfriqueQwen 0.8B | float16, batch 64, 8 processes x 1 card | 3,809 s |
| AfriqueQwen 4B | float16, `parallelize=True`, batch 1, 4 processes x 2 cards | 61,179 s (17 h) |
| Qwen 4B | same | 61,146 s (17 h) |
| AfriqueQwen 9B | batch 4, 4 processes x 2 cards | stopped, no result file |
| Qwen 9B | not started | |

The result file with 2,013 s for Qwen 4B is a rerun that was answered from the cache.

## State of the 9B cache

`results/cache/AfriqueQwen3.5-9B-50Langs-Instruct-v1_rank{0,1,2,3}.db` hold
100,098 / 100,090 / 99,999 / 100,002 entries. All of them are generated strings.
That is the complete generation phase (400,214 requests over 4 processes). There
is no scoring entry, so the run ended at the start of the scoring phase.

How the cache works (lm-eval `CachingLM`, `lm_eval/api/model.py`):

- One SQLite file per process: `<name>_rank<r>.db`.
- The key is a hash of the request text and arguments. Batch size does not enter
  the key, so changing the batch size keeps the cache valid.
- Each process only reads its own file. With a different number of processes the
  documents are dealt out differently and many lookups miss. Keep `4` for
  AfriqueQwen 9B, or merge the four files into every new rank file first (work on
  a copy).
- If every request of a phase is cached, the model is not called for that phase
  (`Requests remaining: 0`).

## Measurements with AfriqueQwen 9B (float16, `parallelize=True`, one process)

Sample: `--limit 40` on one task each of belebele, sib, injongointent, afrixnli
and afrimmlu (2,320 scoring requests), no cache, output outside the repo.

| Cards for the process | Tasks | Batch size | Result |
|---|---|---|---|
| 2 | mixed | 1 | 11.7 requests/s |
| 2 | mixed | 4 | out of memory at once (686 MiB requested, 238 MiB free on the first card) |
| 2 | mixed | auto:4 | crash, see below |
| 4 | mixed | 8 | 11.5 requests/s |
| 4 | mixed | 16 | out of memory at once (3.29 GiB requested) |
| 4 | intent only | 1 | 8.4 requests/s |
| 4 | intent only | 16 | 10.1 requests/s |
| 4 | intent only | 64 | out of memory at once (6.57 GiB requested) |

The accuracies on the sample were identical for every batch size that ran.

What this shows:

- **Batching gains at most 20 %.** One request already saturates a card. While a
  process ran, its cards showed 24 %, 34 % and 32 % utilisation, together about
  90 %: the layers sit on several cards and only one card computes at a time.
- **The memory limit is the output tensor.** Scoring builds logits of size
  batch x prompt length x 248,320 (vocabulary) on the first card of the process.
  With two cards per process that card is almost full of weights (17 GB of
  weights on 2 x 10.57 GiB), so batch 4 does not fit for long prompts. lm-eval
  sorts the longest prompts first, so this crash comes immediately.
- **2 processes x 4 cards is not better than 4 x 2.** The speed per process is
  the same, so half the processes means half the throughput.
- **More than 4 copies of the 9B model do not fit** (5 x 17 GB is more than the
  8 cards hold). 4 computing cards out of 8 is the ceiling for 9B here.

Estimate for the missing scoring phase of AfriqueQwen 9B with 4 processes and
batch size 1: 3.47 million requests at 4 x 11.7 requests/s is about 21 hours. The
sample mix is not the exact production mix, so treat this as a rough figure.

## Things that do not work here

- **`--batch_size auto` (also `auto:N`).** During the probe the model raises
  `RuntimeError: Triton Error [CUDA]: out of memory`. accelerate only treats
  messages that contain `" out of memory."` (with the full stop) as recoverable,
  so the probe does not step down, the run dies. For generation, `auto` would in
  addition probe with the model's maximum length of 262,144 tokens
  (`_detect_batch_size()` without requests in `lm_eval/models/huggingface.py`).
- **`max_memory_per_gpu` together with `accelerate launch`.** With
  `parallelize=True` under `accelerate launch`, lm-eval gives process `r` the
  cards whose index modulo the number of processes equals `r`
  (`_get_accelerate_args`). `max_memory_per_gpu` bypasses that split and offers
  every card to every process.
- **A fixed batch size above 1 for 9B on two cards.** See the table.

## How to resume AfriqueQwen 9B without losing anything

Not done yet. Steps for whoever starts it:

- Check `nvidia-smi`: all 8 cards must be empty. On 2026-12-21 another job held
  cards 0 and 3, and card 6 in phases.
- In `raw_bench.sh` the batch size is hard-coded as `--batch_size 4`. For 9B it
  has to be `1`.
- Start with the same process count as before: `./raw_bench.sh 9B raw_offline 4`.
- Each process should report about 100,000 cached generation requests and
  `Requests remaining: 0` for the generation phase, then start scoring. If it
  starts generating again, stop: the cache is not being found.
- Keep a log. The earlier runs wrote none, so the crash reasons had to be
  reconstructed. Append `2>&1 | tee -a run_9B.log` to the call (`*.log` is
  already in `.gitignore`).

## Backup

`~/AfroBench/cache_backup_2026-12-21/` is a copy of `results/cache/` (32 files,
5.9 GB) with `SHA256SUMS`, made read-only. Verify or restore:

```
cd ~/AfroBench/AfroBench/results/cache
sha256sum -c ~/AfroBench/cache_backup_2026-12-21/SHA256SUMS --quiet
cp -a ~/AfroBench/cache_backup_2026-12-21/<file>.db .   # restore one file
```

`results/cache/` is in `.gitignore`, so this backup is the only second copy of
the cached model answers. The result JSON files are in git.

## What would make scoring much faster (not implemented)

Every answer choice is scored with a full pass over the whole prompt. In the
intent task the same prompt is recomputed 40 times per question. lm-eval only
shares work between choices that are a single token long (belebele). Computing
the prompt once and scoring all choices against the stored attention state would
cut the scoring phase from about 21 hours to an estimated 3 to 5 hours for 9B.

This is a code change in `lm_eval/models/huggingface.py` and the scores would
come from a slightly different numerical path than the 0.8B and 4B results. It
needs a comparison against the current path on a sample before it is used for
results, and it is a decision for the project, not a tuning detail.

Untested idea for the 4B models (already finished): the weights are 8 to 9 GB,
so one copy might fit on one card at batch size 1, which would allow 8 processes
and not 4.

## One thing to check in the results

`results/lite/AfriqueQwen3.5-4B-50Langs-Instruct-v1/McGill-NLP__AfriqueQwen3.5-4B-50Langs-Instruct-v1/results_2026-12-08T14-31-10.611621.json`
contains the result of the plain `Qwen/Qwen3.5-4B` model (see `config.model_args`
in the file). It is a copy of the file in the Qwen3.5-4B folder. The AfriqueQwen
4B result is `results_2026-12-06T06-27-10.235082.json`.
