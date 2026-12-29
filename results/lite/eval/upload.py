#!/usr/bin/env python3
"""Score an lm_eval results file (like script.py) and submit it to afro.offlinebot.app.

    python3 upload.py <results.json> --group "Qwen3.5 0.8B" --model "Qwen3.5 0.8B SFT (3)" [--note "..."]
    python3 upload.py qwen_08_sft2.json --group "Qwen3.5 0.8B" --model "Qwen3.5 0.8B SFT (2)" --dry-run

The submission does not change the board directly: it waits in the site's
*Approve* tab until an admin approves it (API.md, POST /submissions).
Task names sent: intent, math, mmlu, mt, nli, rc, topic, overall.
"""
import argparse, collections, json, sys, urllib.error, urllib.request

PRIORITY = ["acc", "f1", "exact_match", "chrf", "bleu"]
LITE = {   # same mapping as script.py
    "afrixnli": "nli", "injongointent": "intent", "flores": "mt", "afrimmlu": "mmlu",
    "afrimgsm": "math", "sib": "topic", "belebele": "rc",
}


def pick(metrics):
    numeric = {k.split(",")[0]: v for k, v in metrics.items() if isinstance(v, (int, float))}
    for name in PRIORITY:
        if name in numeric:
            v = numeric[name]
            return v * 100 if v <= 1 else v
    for v in numeric.values():
        return v * 100 if v <= 1 else v
    return None


def score(path):
    d = json.load(open(path))
    cat = collections.defaultdict(list)
    for task, m in d["results"].items():
        v = pick(m)
        c = LITE.get(task.split("_")[0])
        if v is not None and c is not None:
            cat[c].append(v)
    missing = sorted(set(LITE.values()) - set(cat))
    if missing:
        sys.exit(f"categories missing in {path}: {missing} - incomplete run?")
    means = {c: round(sum(v) / len(v), 3) for c, v in sorted(cat.items())}
    means["overall"] = round(sum(means.values()) / len(means), 3)
    pretrained = d.get("config", {}).get("model_args", {})
    if isinstance(pretrained, dict):
        pretrained = pretrained.get("pretrained")
    return means, pretrained


def request(method, url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", "User-Agent": "afrobench-upload"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read()).get("error")
        except Exception:
            msg = e.reason
        return e.code, msg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="lm_eval results json (e.g. qwen_08_sft2.json)")
    ap.add_argument("--group", required=True, help='group on the board, e.g. "Qwen3.5 0.8B"')
    ap.add_argument("--model", required=True, help="model name on the board (same name = same model, overwrites)")
    ap.add_argument("--note", default="", help="optional note, up to 1000 chars")
    ap.add_argument("--url", default="https://afro.offlinebot.app/api")
    ap.add_argument("--dry-run", action="store_true", help="only show what would be sent")
    ap.add_argument("--new-group", action="store_true",
                    help="allow a group that does not exist on the board yet (otherwise: abort, likely a typo)")
    args = ap.parse_args()

    scores, pretrained = score(args.file)
    body = {"group": args.group.strip(), "model": args.model.strip(), "scores": scores}
    if args.note:
        body["note"] = args.note
    print(f"file:  {args.file}  (pretrained: {pretrained})")
    print(json.dumps(body, indent=2))

    # task names must exist on the board exactly
    status, tasks = request("GET", args.url + "/tasks")
    if status == 200 and isinstance(tasks, list):
        names = {t["name"] for t in tasks}
        unknown = [k for k in scores if k not in names]
        if unknown:
            print(f"!! tasks not on the board: {unknown} (board has: {sorted(names)})")
            if not args.dry_run:
                sys.exit("aborted - nothing sent")
    else:
        print(f"!! could not read {args.url}/tasks ({status}: {tasks})")

    # group must exist unless --new-group (catches typos like "Qwen 0.8B" vs "Qwen0.8B")
    status, groups = request("GET", args.url + "/groups")
    if status == 200 and isinstance(groups, list):
        gnames = [g["name"] for g in groups]
        if body["group"] not in gnames:
            print(f"!! group \"{body['group']}\" is not on the board (board has: {gnames})")
            if not args.new_group and not args.dry_run:
                sys.exit("aborted - nothing sent (use --new-group to create it)")
    status, models = request("GET", args.url + "/models")
    if status == 200 and isinstance(models, list) and body["model"] in [m["name"] for m in models]:
        print(f"note: model \"{body['model']}\" already exists - approving overwrites its scores")

    if args.dry_run:
        print("dry run - nothing sent")
        return
    status, res = request("POST", args.url + "/submissions", body)
    if status == 201:
        print(f"submitted (id {res.get('id')}) - approve it in the Approve tab")
    else:
        sys.exit(f"failed ({status}): {res}")


if __name__ == "__main__":
    main()
