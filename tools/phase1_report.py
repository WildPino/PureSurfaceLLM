"""Summarize Phase 1 eval results from the per-task jsonl files.

Accuracy at a smaller budget B counts an item as correct only if it was correct and used <= B completion tokens:
with the same seed and sampling the sequence up to B is identical, so a longer answer would have been cut off.

  python tools/phase1_report.py bench/kaggle/psl-phase1-full-*/results
"""

import glob
import json
import os
import statistics as st
import sys

BUDGETS = (8192, 16384)
TASK_ORDER = ["mmlu_pro", "math500", "aime25", "ifeval", "humaneval"]


def load(dirs):
    rows = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*__*.jsonl"))):
            model, task = os.path.basename(f)[:-6].split("__")
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                key = (model, task, r["id"])
                # A later successful answer replaces an earlier failed one (retry runs).
                if key not in rows or rows[key].get("finish") == "error":
                    rows[key] = r
    by = {}
    for (model, task, _), r in rows.items():
        by.setdefault((model, task), []).append(r)
    return by


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0


def main(dirs):
    by = load(dirs)
    models = sorted({m for m, _ in by})
    head = ("| Model | Task | n | Acc | " + " | ".join(f"Acc @{b // 1024}k" for b in BUDGETS)
            + " | Truncated | Errors | Median tokens | p90 tokens |")
    print(head)
    print("|---|---|---:|---:|" + "---:|" * len(BUDGETS) + "---:|---:|---:|---:|")
    for m in models:
        for t in [t for t in TASK_ORDER if (m, t) in by]:
            rs = by[(m, t)]
            n = len(rs)
            acc = sum(r["correct"] for r in rs) / n
            at = [sum(r["correct"] and (r["completion_tokens"] or 0) <= b for r in rs) / n for b in BUDGETS]
            trunc = sum(r["finish"] == "length" for r in rs)
            errs = sum(r["finish"] == "error" for r in rs)
            toks = [r["completion_tokens"] or 0 for r in rs if r["finish"] == "stop"]
            print(f"| {m} | {t} | {n} | {acc:.3f} | " + " | ".join(f"{a:.3f}" for a in at)
                  + f" | {trunc} | {errs} | {st.median(toks) if toks else 0:.0f} | {pct(toks, 0.9)} |")


if __name__ == "__main__":
    main(sys.argv[1:])
