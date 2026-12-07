"""All the gate numbers in one run: correctness against llama.cpp, decode, prefill and long context.

    python tools/final_bench.py [--rounds 4] [--cool 60] [--skip-long] [--only G2,G3] [--out bench/raw/final.md]
                                [--model models/<name>] [--ref models/<name>.gguf]

--model is psl's model (.psw without the extension, default UD-Q2_K_XL). llama.cpp's decode and prefill baseline
stays the UD-Q2_K_XL file; for G2 it scores --ref, the same weights as --model in a format stock llama.cpp reads
(for the IQ2_K models, their exact Q6_K rewrite from tools/iq2_to_q6k.py).

1. Tokenizer: psl --tokenize against llama.cpp's tokenizer on the repo's documents (ids must be identical).
2. G2, correctness: a greedy psl run on a fixed chat prompt gives a 600+-token sequence (ref/g2gen-seq.txt, made
   once); llama.cpp scores it with flash attention on and off (llama-dump), psl with --batch-check; top-1 agreement
   with llama.cpp FA, next to llama.cpp's own FA / no-FA agreement (tools/g2_agree.py).
3. G3, decode: tools/g3_bench.py (llama.cpp tg128 against psl plain and MTP, alternating, idle before each).
4. G4, prefill: tools/g4_bench.py (llama.cpp pp512 against psl on 512 tokens, alternating, idle before each).
5. G4, long context: a ~31.5k-token prompt made of the repo's own text (TTFT), its KV state saved with
   --prompt-cache; then decode at 32k (state reloaded) and after a short prompt, alternating, idle before each.
The numbers go to stdout and to --out (markdown).
"""
import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "models", "gemma-4-26B-A4B-it-UD-Q2_K_XL")
MODEL = BASE  # psl's model, set by --model
REF = BASE + ".gguf"  # llama.cpp's file for G2, set by --ref
PSL = os.path.join(ROOT, "build", "psl.exe")
DUMP = os.path.join(ROOT, "build", "llama-dump.exe")
PY = sys.executable
G2_PROMPT = ("Spiegami in modo dettagliato come funziona la cache KV in un modello transformer durante la "
             "generazione di testo, e perché la sua quantizzazione a 8 bit riduce il traffico di memoria.")


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)


def psl_tokenize(text_path):
    p = run([PSL, "-m", MODEL + ".psw", "--tokenize", text_path], check=True)
    return p.stdout.strip().split(",")


def llama_tokenize(text_path, out):
    run([DUMP, "-m", BASE + ".gguf", "-f", text_path, "--raw", "--tokens", "--tokens-out", out], check=True)
    return open(out).read().replace("\n", ",").strip(",").split(",")


def chat(text):
    return "<|turn>user\n" + text + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def tokenizer_check(tmp, lines):
    files = sorted(glob.glob(os.path.join(ROOT, "docs", "*.md"))) + [os.path.join(ROOT, "README.md")]
    bad, total = 0, 0
    for f in files:
        mine = psl_tokenize(f)
        ref = llama_tokenize(f, os.path.join(tmp, "tok.txt"))
        bad += mine != ref
        total += len(ref)
    lines.append(f"- Tokenizer: {len(files) - bad}/{len(files)} documents with ids identical to llama.cpp's "
                 f"({total} tokens).")


def g2(tmp, lines):
    seq = os.path.join(ROOT, "ref", "g2gen-seq.txt")
    os.makedirs(os.path.dirname(seq), exist_ok=True)
    if not os.path.exists(seq):  # a greedy continuation of the prompt, scored afterwards by both engines
        pf = os.path.join(tmp, "g2.txt")
        write(pf, chat(G2_PROMPT))
        prompt = psl_tokenize(pf)
        gen = os.path.join(tmp, "g2gen.txt")
        write(os.path.join(tmp, "g2p.txt"), ",".join(prompt))
        run([PSL, "-m", MODEL + ".psw", "--tokens-file", os.path.join(tmp, "g2p.txt"), "-n", "640", "-q", "--text",
             "--ids-out", gen], check=True)
        ids = prompt + open(gen).read().split()
        write(seq, ",".join(ids))
    fa, nofa, mine = (os.path.join(tmp, n) for n in ("g2-fa.txt", "g2-nofa.txt", "g2-psl.txt"))
    for out, extra in ((fa, []), (nofa, ["--no-fa"])):
        # 8 threads, as the references of P2.1: llama.cpp's results change with the thread count
        p = run([DUMP, "-m", REF, "--tokens-in", seq, "--no-dump", "-t", "8"] + extra)
        write(out, p.stdout + p.stderr)
    p = run([PSL, "-m", MODEL + ".psw", "--tokens-file", seq, "-n", "0", "--batch-check"])
    write(mine, p.stdout)
    p = run([PY, os.path.join(ROOT, "tools", "g2_agree.py"), fa, nofa, mine], check=True)
    agree = [l for l in p.stdout.splitlines() if l.startswith(("C:", "/", tmp[:2])) or ": all " in l]
    lines.append("- G2, top-1 agreement with llama.cpp (FA) on the same sequence:")
    for l in agree:
        name = "llama.cpp no-FA" if "nofa" in l else "psl"
        lines.append(f"  - {name}: {l.split(': ', 1)[1]}")


def g3(rounds, cool, lines):
    p = run([PY, os.path.join(ROOT, "tools", "g3_bench.py"), "--rounds", str(rounds), "--cool", str(cool),
             "--psl-model", MODEL],
            check=True)
    lines.append("- G3, decode (llama.cpp tg128 vs psl, same thermal state):")
    lines += ["  " + l for l in p.stdout.splitlines() if l.startswith("|") or l.startswith("mean")]


def g4(rounds, cool, lines):
    p = run([PY, os.path.join(ROOT, "tools", "g4_bench.py"), "--rounds", str(rounds), "--cool", str(cool),
             "--psl-model", MODEL],
            check=True)
    lines.append("- G4, prefill (llama.cpp pp512 vs psl, 512 tokens):")
    lines += ["  " + l for l in p.stdout.splitlines() if l.startswith("|") or l.startswith("mean")]


def long_context(tmp, rounds, cool, lines):
    # the repo's own text, about 31.5k tokens, as one user message
    parts = sorted(glob.glob(os.path.join(ROOT, "docs", "*.md"))) + [os.path.join(ROOT, "bench", "RESULTS.md")]
    parts += sorted(glob.glob(os.path.join(ROOT, "engine", "*.c")))
    text = "Riassumi i punti principali di questi documenti e del codice.\n\n"
    for f in parts:
        text += "\n\n=== " + os.path.relpath(f, ROOT) + " ===\n" + open(f, encoding="utf-8").read()
    pf, ids = os.path.join(tmp, "long.txt"), os.path.join(tmp, "long-ids.txt")
    lo, hi = 1000, len(text)
    while hi - lo > 200:  # the longest prefix that stays within 31.5k tokens
        mid = (lo + hi) // 2
        write(pf, chat(text[:mid]))
        if len(psl_tokenize(pf)) <= 31500:
            lo = mid
        else:
            hi = mid
    write(pf, chat(text[:lo]))
    write(ids, ",".join(psl_tokenize(pf)))
    short = os.path.join(tmp, "short-ids.txt")
    write(pf, chat("Raccontami una breve storia."))
    write(short, ",".join(psl_tokenize(pf)))
    # TTFT: the long prompt once, its KV state saved; then decode at 32k (state reloaded, no new prefill) and at empty
    # context, alternating, each the warm second repetition of its process
    cache = os.path.join(tmp, "long.kv")
    pat = r"prompt: (\d+) tokens in ([\d.]+) s \(([\d.]+) t/s\); generation: (\d+) tokens, ([\d.]+) t/s"

    def psl(f, reps, extra=()):
        p = run([PSL, "-m", MODEL + ".psw", "--tokens-file", f, "-n", "128", "--ctx", "32768", "-q", "--text",
                 "-r", str(reps)] + list(extra))
        return re.findall(pat, p.stderr)[-1]

    n, ttft, pps, _, _ = psl(ids, 1, ["--prompt-cache", cache])
    dec = {"32k": [], "empty": []}
    for r in range(rounds):
        order = (("32k", ids), ("empty", short)) if r % 2 == 0 else (("empty", short), ("32k", ids))
        for name, f in order:
            time.sleep(cool)
            dec[name].append(float(psl(f, 2, ["--prompt-cache", cache] if name == "32k" else [])[4]))
    d32, d0 = (sum(dec[k]) / len(dec[k]) for k in ("32k", "empty"))
    lines.append(f"- G4, long context: {n}-token prompt, TTFT {float(ttft):.0f} s ({pps} t/s).")
    lines.append(f"- G4, decode at 32k vs empty context, {rounds} rounds alternating: "
                 f"{', '.join(f'{a:.1f}/{b:.1f}' for a, b in zip(dec['32k'], dec['empty']))} t/s; "
                 f"mean {d32:.2f} vs {d0:.2f} t/s: {100 * d32 / d0:.0f}%.")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--cool", type=float, default=60)
    ap.add_argument("--skip-long", action="store_true")
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--ref", default=BASE + ".gguf")
    ap.add_argument("--only", default="", help="comma-separated steps to run: tokenizer,G2,G3,G4,long")
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "raw", time.strftime("final-%Y%m%d-%H%M.md")))
    args = ap.parse_args()
    global MODEL, REF
    MODEL, REF = os.path.abspath(args.model), os.path.abspath(args.ref)
    tmp = tempfile.mkdtemp()
    lines = [f"# Final numbers, {time.strftime('%Y-%m-%d %H:%M')}", "",
             f"psl: `{os.path.relpath(MODEL, ROOT)}.psw`; G2 reference: `{os.path.relpath(REF, ROOT)}`; "
             f"llama.cpp decode/prefill baseline: `{os.path.relpath(BASE, ROOT)}.gguf`.", ""]
    steps = [("tokenizer", lambda: tokenizer_check(tmp, lines)), ("G2", lambda: g2(tmp, lines)),
             ("G3", lambda: g3(args.rounds, args.cool, lines)), ("G4 prefill", lambda: g4(args.rounds, args.cool, lines))]
    if not args.skip_long:
        steps.append(("G4 long context", lambda: long_context(tmp, args.rounds, args.cool, lines)))
    if args.only:
        keep = {x.strip().lower() for x in args.only.split(",")}
        steps = [(n, f) for n, f in steps if n.lower() in keep or n.lower().split()[0] in keep or
                 ("long" in keep and "long" in n)]
    for name, fn in steps:
        t = time.time()
        n0 = len(lines)
        fn()
        print("\n".join(lines[n0:]), f"\n  ({name}: {time.time() - t:.0f} s)", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    write(args.out, "\n".join(lines) + "\n")
    print("written to", args.out)


if __name__ == "__main__":
    main()
