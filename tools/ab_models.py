"""Decode speed of two .psw files of the same model, measured in the same thermal state.

    python tools/ab_models.py A.psw B.psw [--rounds 10] [--cool 90] [--threads 10]

Each round runs psl on one chat prompt for each file, back to back, the order alternating from round to round, each
run after --cool seconds of idle time: --ab (plain, MTP, plain, MTP; the first pair is a warm-up), 256 tokens, MTP with
the default 3 drafts / p 0.85 and the 32k draft vocabulary. As in tools/g3_bench.py, the outputs of each file must be
identical with and without MTP. With --prefill each round also times a 512-token prompt per file (tools/g4_bench.py),
in its own alternating pass. Prints one line per round and the mean ratios B / A.
"""
import argparse
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import g3_bench  # noqa: E402
import g4_bench  # noqa: E402
from mtp_bench import PROMPTS, tokenize  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--cool", type=float, default=0)
    ap.add_argument("--prefill", action="store_true")
    args = ap.parse_args()
    tmp = tempfile.mkdtemp()
    ids = []
    for i, prompt in enumerate(PROMPTS):
        ids.append(os.path.join(tmp, f"p{i}.txt"))
        tokenize("<|turn>user\n" + prompt + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", ids[-1])
    na, nb = (os.path.basename(p) for p in (args.a, args.b))
    print(f"A = {na}, B = {nb}\n")
    print("| round | prompt | A plain | B plain | A MTP | B MTP | B / A plain | B / A MTP |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|")
    rp, rm = [], []
    for r in range(args.rounds):
        k = r % len(PROMPTS)
        res = {}
        for which in ("a", "b") if r % 2 == 0 else ("b", "a"):
            time.sleep(args.cool)
            g3_bench.MODEL = os.path.splitext(getattr(args, which))[0]
            res[which] = g3_bench.psl_ab(ids[k], args.threads)
        (ap_, am), (bp, bm) = res["a"], res["b"]
        rp.append(bp / ap_)
        rm.append(bm / am)
        print(f"| {r + 1} | {PROMPTS[k][:40]}… | {ap_:.1f} | {bp:.1f} | {am:.1f} | {bm:.1f} | ×{bp / ap_:.3f} | "
              f"×{bm / am:.3f} |", flush=True)
    print(f"mean B / A: plain ×{sum(rp) / len(rp):.3f}, MTP ×{sum(rm) / len(rm):.3f}; each file's outputs identical "
          "with and without MTP")
    if args.prefill:
        p512 = os.path.join(tmp, "p512.txt")
        with open(os.path.join(ROOT, "ref", "g2gen-seq.txt")) as f:
            toks = f.read().strip().split(",")[:512]
        with open(p512, "w") as f:
            f.write(",".join(toks))
        print("\n| round | A 512-token prompt t/s | B 512-token prompt t/s | B / A |")
        print("|---:|---:|---:|---:|")
        rf = []
        for r in range(args.rounds):
            res = {}
            for which in ("a", "b") if r % 2 == 0 else ("b", "a"):
                time.sleep(args.cool)
                g4_bench.MODEL = os.path.splitext(getattr(args, which))[0]
                res[which] = g4_bench.psl_pp(p512, args.threads)
            rf.append(res["b"] / res["a"])
            print(f"| {r + 1} | {res['a']:.1f} | {res['b']:.1f} | ×{rf[-1]:.3f} |", flush=True)
        print(f"mean B / A prefill ×{sum(rf) / len(rf):.3f}")


if __name__ == "__main__":
    main()
