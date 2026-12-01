"""Re-score MATH-500 result files offline (no server needed).

Older result files have no 'gold' field; it is looked up by id in the MATH-500 test split
(fetched as raw JSONL, so the 'datasets' package is not needed).

  python tools/rescore_math.py bench/kaggle/*/results/*__math500.jsonl
"""

import json
import logging
import os
import sys
import urllib.request

MATH500_URL = "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"))
import harness  # noqa: E402


def main(paths):
    logging.disable(logging.WARNING)  # math_verify warns on every call when its timeout is off
    gold = {}
    for p in paths:
        rows = [json.loads(line) for line in open(p, encoding="utf-8")]
        if any(not r.get("gold") for r in rows) and not gold:
            with urllib.request.urlopen(MATH500_URL, timeout=60) as resp:
                gold = {f"math500/{ex['unique_id']}": ex["answer"]
                        for ex in map(json.loads, resp.read().decode("utf-8").splitlines()) if ex}
        for r in rows:
            r["gold"] = r.get("gold") or gold[r["id"]]
            r["correct"], r["detail"] = harness.score_math(r["content"], r["gold"])
            r["detail"] = str(r["detail"])[:500]
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        acc = sum(r["correct"] for r in rows) / max(1, len(rows))
        trunc = sum(r.get("finish") == "length" for r in rows)
        print(f"{p}: n={len(rows)} accuracy={acc:.4f} truncated={trunc}")


if __name__ == "__main__":
    main(sys.argv[1:])
