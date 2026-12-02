"""Plain greedy decoding against MTP speculative decoding on a few chat prompts (Italian and code).

For each prompt and MTP configuration: the chat template without thinking, tokenized with llama.cpp's tokenizer
(build/llama-dump.exe), then one build/psl.exe process with --ab, whose repetitions alternate plain decoding and MTP.
The Surface's memory bandwidth drops by up to half when the chip is hot, so speeds of separate runs are not
comparable; consecutive plain / MTP runs are. The first pair is a warm-up (page faults); the speedup is the mean
ratio over the other pairs. The generated text must be the same in every repetition.

    python tools/mtp_bench.py [--n 256] [--confs 3:0.85,3:0.85:16384] [--pairs 3] [--threads 10]

A configuration is K (draft K tokens per step), K:P (draft up to K, stopping below head probability P; 0 never
stops) or K:P:V (the same with the draft restricted to the first V ids of data/gemma4-draft-vocab.txt).
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "gemma-4-26B-A4B-it-UD-Q2_K_XL")
HEAD = os.path.join(ROOT, "models", "mtp-gemma-4-26B-A4B-it-Q4_0.psw")
VOCAB = os.path.join(ROOT, "data", "gemma4-draft-vocab.txt")
PROMPTS = [
    "Spiegami in modo semplice come funziona la fotosintesi.",
    "Scrivi una breve email al mio capo per chiedere un giorno di ferie venerdì prossimo.",
    "Write a Python function that reads a CSV file and returns the mean of a numeric column, with error handling.",
    "Quali sono le differenze principali tra TCP e UDP? Rispondi con un elenco puntato.",
    "Implement binary search in C and explain its complexity.",
]


def tokenize(text, path):
    subprocess.run([os.path.join(ROOT, "build", "llama-dump.exe"), "-m", MODEL + ".gguf", "-p", text, "--raw",
                    "--tokens", "--tokens-out", path], check=True, capture_output=True)


def run_ab(ids, n, threads, conf, pairs):
    """Returns [(plain t/s, MTP t/s)] for the warm pairs, the MTP counters of the last run, the tokens per run."""
    k, _, rest = conf.partition(":")
    pmin, _, vocab = rest.partition(":")
    cmd = [os.path.join(ROOT, "build", "psl.exe"), "-m", MODEL + ".psw", "--tokens-file", ids, "-n", str(n), "--text",
           "-r", str(2 * (pairs + 1)), "-t", str(threads), "--ab", "--mtp", HEAD, "--draft", k]
    cmd += ["--p-min", pmin or "0"]
    if vocab:
        cmd += ["--draft-vocab", VOCAB, "--draft-n", vocab]
    p = subprocess.run(cmd, capture_output=True, check=True)
    out, err = p.stdout, p.stderr.decode("utf-8", "replace")
    reps = 2 * (pairs + 1)
    if len(out) % reps or out != out[:len(out) // reps] * reps:
        print(f"OUTPUT DIFFERS between plain and MTP runs ({conf})", file=sys.stderr)
        sys.exit(1)
    gen = [(int(a), float(b)) for a, b in re.findall(r"generation: (\d+) tokens, ([\d.]+) t/s", err)]
    mtp = re.findall(r"MTP: (\d+) steps, (\d+) drafted, (\d+) accepted .*?, ([\d.]+) tokens per step", err)
    speeds = [(gen[2 * i][1], gen[2 * i + 1][1]) for i in range(1, pairs + 1)]
    return speeds, mtp[-1], gen[-1][0]


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # the tables use arrows and ×, also when redirected
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--confs", default="3:0.85")
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()
    confs = args.confs.split(",")
    tmp = tempfile.mkdtemp()
    tot = {c: [0.0, 0.0, 0, 0, [], 0] for c in confs}  # plain s, MTP s, drafted, accepted, ratios, tokens
    print("| prompt | " + " | ".join(f"MTP {c}: plain → MTP t/s (×), accepted, tokens/step" for c in confs) + " |")
    print("|---|" + "---:|" * len(confs))
    for i, prompt in enumerate(PROMPTS):
        ids = os.path.join(tmp, f"p{i}.txt")
        tokenize("<|turn>user\n" + prompt + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", ids)
        cells = []
        for c in confs:
            speeds, (steps, drafted, accepted, per_step), ntok = run_ab(ids, args.n, args.threads, c, args.pairs)
            ratios = [m / p for p, m in speeds]
            t = tot[c]
            t[0] += sum(ntok / p for p, _ in speeds)
            t[1] += sum(ntok / m for _, m in speeds)
            t[2] += int(drafted)
            t[3] += int(accepted)
            t[4] += ratios
            t[5] += ntok * len(speeds)
            plain = len(speeds) / sum(1 / p for p, _ in speeds)
            mtp = len(speeds) / sum(1 / m for _, m in speeds)
            cells.append(f"{plain:.1f} → {mtp:.1f} (×{sum(ratios) / len(ratios):.2f}), "
                         f"{100 * int(accepted) / max(1, int(drafted)):.0f}%, {per_step}")
        print(f"| {prompt[:40]}… | " + " | ".join(cells) + " |", flush=True)
    cells = []
    for c in confs:
        t = tot[c]
        n_runs = len(t[4])
        cells.append(f"**×{sum(t[4]) / n_runs:.2f}** ({t[5] / t[0]:.1f} → {t[5] / t[1]:.1f}), "
                     f"{100 * t[3] / max(1, t[2]):.0f}%")
    print("| **all** | " + " | ".join(cells) + " |")
    print("outputs identical with and without MTP")


if __name__ == "__main__":
    main()
