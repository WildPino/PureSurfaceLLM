"""Gate G4, prefill: psl against the stock llama.cpp baseline (pp512), measured in the same thermal state.

Each round runs, back to back:
1. llama.cpp `llama-bench` pp512 (stock, CPU, 10 threads as in P2.2: warm-up + 5 repetitions, the mean of the last 3);
2. psl on a 512-token prompt (the first 512 tokens of ref/g2gen-seq.txt), 5 repetitions in one process, the mean of
   the last 2.
The two engines read different files (.gguf, .psw) that do not both fit in RAM, so each one first pages its weights
back in: for psl that takes up to three passes over the prompt (P4.2), hence the repetitions left out.
The order alternates from one round to the next. With --cool S each engine starts after S seconds of idle time, so that
both are measured from the same (cool) thermal state instead of whatever the previous run left.

    python tools/g4_bench.py [--rounds 6] [--cool 90] [--psl-model models/<name>]   (psl's .psw without the
                                                                                 extension; llama.cpp keeps the
                                                                                 UD-Q2_K_XL baseline file)
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "gemma-4-26B-A4B-it-UD-Q2_K_XL")


def llama_pp(llama, threads):
    p = subprocess.run([llama, "-m", MODEL + ".gguf", "-dev", "none", "-t", str(threads), "-p", "512", "-n", "0",
                        "-r", "5", "-o", "json"], capture_output=True, check=True)
    m = re.search(r'"samples_ts": \[([^\]]*)\]', p.stdout.decode("utf-8", "replace"))
    ts = [float(x) for x in m.group(1).split(",")][-3:]
    return sum(ts) / len(ts)


def psl_pp(ids, threads, model=MODEL):
    p = subprocess.run([os.path.join(ROOT, "build", "psl.exe"), "-m", model + ".psw", "--tokens-file", ids, "-n", "1",
                        "-q", "-r", "5", "-t", str(threads)], capture_output=True, check=True)
    ts = [float(x) for x in re.findall(r"prompt: \d+ tokens in [\d.]+ s \(([\d.]+) t/s\)",
                                       p.stderr.decode("utf-8", "replace"))]
    return sum(ts[-2:]) / 2


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--llama", default="C:/Develop/ext/llama.cpp/build/bin/llama-bench.exe")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--cool", type=float, default=0)
    ap.add_argument("--psl-model", default=MODEL)
    args = ap.parse_args()
    ids = os.path.join(tempfile.mkdtemp(), "p512.txt")
    with open(os.path.join(ROOT, "ref", "g2gen-seq.txt")) as f:
        toks = f.read().strip().split(",")[:512]
    with open(ids, "w") as f:
        f.write(",".join(toks))
    print("| round | llama.cpp pp512 t/s | psl 512-token prompt t/s | psl / llama.cpp |")
    print("|---:|---:|---:|---:|")
    ratios = []
    for r in range(args.rounds):
        res = {}
        for eng in (("llama", "psl") if r % 2 == 0 else ("psl", "llama")):
            time.sleep(args.cool)
            res[eng] = llama_pp(args.llama, args.threads) if eng == "llama" else psl_pp(ids, args.threads, args.psl_model)
        lt, pt = res["llama"], res["psl"]
        ratios.append(pt / lt)
        print(f"| {r + 1} | {lt:.1f} | {pt:.1f} | ×{pt / lt:.2f} |", flush=True)
    srt = sorted(ratios)
    print(f"mean ×{sum(ratios) / len(ratios):.2f}, median ×{(srt[(len(srt) - 1) // 2] + srt[len(srt) // 2]) / 2:.2f}")


if __name__ == "__main__":
    main()
