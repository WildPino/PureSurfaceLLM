"""Gate G3: psl with MTP against the stock llama.cpp baseline, measured in the same thermal state.

The Surface's memory bandwidth halves when the chip is hot (P3.3), so the G0 baseline number (22.2 t/s, measured
cool) cannot be compared with a later run. Each round instead runs, back to back:
1. llama.cpp `llama-bench` tg128 (stock, CPU, as in P2.2: warm-up + 5 repetitions in one process, the last 3 kept);
2. psl on one chat prompt with --ab (plain, MTP, plain, MTP; the first pair is a warm-up), 256 tokens, MTP with the
   default 3 drafts / p 0.85 and the 32k draft vocabulary.

    python tools/g3_bench.py [--rounds 10] [--cool 90] [--llama C:/Develop/ext/llama.cpp/build/bin/llama-bench.exe]
                             [--psl-model models/<name>]   (psl's .psw without the extension; llama.cpp keeps the
                                                           UD-Q2_K_XL baseline file)

With --cool S each engine starts after S seconds of idle time and the order alternates from round to round, so that
both are measured from the same (cool) state: without it, a short llama-bench run can stay cool while the longer psl
run that follows heats the machine (bench/RESULTS.md, P5.2).

Prints one line per round and the mean ratios. The psl outputs must be identical with and without MTP.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from mtp_bench import HEAD, MODEL, PROMPTS, VOCAB, tokenize  # noqa: E402


def llama_tg(llama, threads):
    # psl and llama.cpp read different files, which do not both fit in RAM: the first runs of each process page their
    # weights back in, so take the mean of the last 3 of 5 repetitions
    p = subprocess.run([llama, "-m", MODEL + ".gguf", "-dev", "none", "-t", str(threads), "-p", "0", "-n", "128",
                        "-r", "5", "-o", "json"], capture_output=True, check=True)
    m = re.search(r'"samples_ts": \[([^\]]*)\]', p.stdout.decode("utf-8", "replace"))
    ts = [float(x) for x in m.group(1).split(",")]
    return sum(ts[-3:]) / 3


def psl_ab(ids, threads, model=MODEL):
    cmd = [os.path.join(ROOT, "build", "psl.exe"), "-m", model + ".psw", "--tokens-file", ids, "-n", "256", "--text",
           "-r", "4", "-t", str(threads), "--ab", "--mtp", HEAD]
    if os.path.exists(VOCAB):
        cmd += ["--draft-vocab", VOCAB, "--draft-n", "32768"]
    p = subprocess.run(cmd, capture_output=True, check=True)
    out = p.stdout
    if out != out[:len(out) // 4] * 4:
        print("OUTPUT DIFFERS between plain and MTP runs", file=sys.stderr)
        sys.exit(1)
    gen = [float(b) for b in re.findall(r"generation: \d+ tokens, ([\d.]+) t/s", p.stderr.decode("utf-8", "replace"))]
    return gen[2], gen[3]


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # the tables use arrows and ×, also when redirected
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--llama", default="C:/Develop/ext/llama.cpp/build/bin/llama-bench.exe")
    ap.add_argument("--llama-threads", type=int, default=8)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--cool", type=float, default=0)
    ap.add_argument("--psl-model", default=MODEL)
    args = ap.parse_args()
    tmp = tempfile.mkdtemp()
    ids = []
    for i, prompt in enumerate(PROMPTS):
        ids.append(os.path.join(tmp, f"p{i}.txt"))
        tokenize("<|turn>user\n" + prompt + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", ids[-1])
    print("| round | prompt | llama.cpp tg128 | psl plain | psl MTP | MTP / llama.cpp |")
    print("|---:|---|---:|---:|---:|---:|")
    r_plain, r_mtp = [], []
    for r in range(args.rounds):
        k = r % len(PROMPTS)
        res = {}
        for eng in (("llama", "psl") if r % 2 == 0 or not args.cool else ("psl", "llama")):
            time.sleep(args.cool)
            res[eng] = llama_tg(args.llama, args.llama_threads) if eng == "llama" else psl_ab(ids[k], args.threads, args.psl_model)
        lt, (plain, mtp) = res["llama"], res["psl"]
        r_plain.append(plain / lt)
        r_mtp.append(mtp / lt)
        print(f"| {r + 1} | {PROMPTS[k][:40]}… | {lt:.1f} | {plain:.1f} | {mtp:.1f} | ×{mtp / lt:.2f} |", flush=True)
    print(f"mean psl plain / llama.cpp ×{sum(r_plain) / len(r_plain):.2f}, "
          f"psl MTP / llama.cpp ×{sum(r_mtp) / len(r_mtp):.2f}; outputs identical with and without MTP")


if __name__ == "__main__":
    main()
