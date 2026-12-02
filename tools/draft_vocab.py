"""Builds the reduced draft vocabulary of the MTP head (FR-Spec): token ids ranked by how often the main model
generates them.

Runs build/psl.exe (greedy, with the MTP head when present: same output, faster) on a fixed set of chat prompts in
Italian, English and code, some with thinking on, counts the generated token ids, and writes them ranked by count;
ids never seen follow in id order (the BPE merge order, a rough frequency order). The prompts are disjoint from the
ones of tools/mtp_bench.py, which measures the result.

    python tools/draft_vocab.py [--n 320] [--out data/gemma4-draft-vocab.txt] [--keep 65536]

psl takes the file with --draft-vocab and its first N ids with --draft-n N.
"""
import argparse
import collections
import os
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "gemma-4-26B-A4B-it-UD-Q2_K_XL")
HEAD = os.path.join(ROOT, "models", "mtp-gemma-4-26B-A4B-it-Q4_0.psw")
N_VOCAB = 262144

# (prompt, thinking)
PROMPTS = [
    ("Raccontami la storia dell'Impero romano in poche frasi.", False),
    ("Come si prepara una carbonara tradizionale? Elenca ingredienti e passaggi.", False),
    ("Quali sono i vantaggi e gli svantaggi del lavoro da remoto?", False),
    ("Spiegami cos'è l'inflazione e perché le banche centrali alzano i tassi.", False),
    ("Scrivi una poesia breve sull'autunno a Milano.", False),
    ("Dammi un piano di allenamento settimanale per iniziare a correre.", False),
    ("Riassumi la trama dei Promessi Sposi.", False),
    ("Come funziona un motore elettrico? Spiegalo a uno studente delle superiori.", False),
    ("Scrivi una lettera formale per contestare una multa.", False),
    ("Quali libri consiglieresti a chi vuole imparare la finanza personale?", False),
    ("Che differenza c'è tra un virus e un batterio?", False),
    ("Organizza un itinerario di tre giorni a Napoli.", False),
    ("Perché il cielo è blu? Rispondi in modo preciso.", True),
    ("Un treno parte alle 9:40 e arriva alle 13:15. Quanto dura il viaggio? Spiega il calcolo.", True),
    ("Scrivi una funzione Python che verifica se una stringa è palindroma, con commenti in italiano.", False),
    ("Explain the difference between a process and a thread.", False),
    ("Write a short cover letter for a junior data analyst position.", False),
    ("What are the main causes of the French Revolution?", False),
    ("Give me five tips to improve my sleep, with a short explanation for each.", False),
    ("Summarize how vaccines train the immune system.", False),
    ("Describe the water cycle for a ten-year-old.", False),
    ("What is the difference between machine learning and deep learning?", False),
    ("Plan a healthy vegetarian menu for one week.", False),
    ("A farmer has 17 sheep and all but 9 run away. How many are left? Explain.", True),
    ("Is 391 a prime number? Show your reasoning.", True),
    ("Write a Rust function that parses a comma-separated list of integers and returns their sum.", False),
    ("Write a JavaScript debounce function and explain when to use it.", False),
    ("Write a SQL query that returns the top 5 customers by total order value, with the table schema.", False),
    ("Explain what this does: `[x for x in range(100) if x % 3 == 0 and x % 5 != 0]`", False),
    ("Write a bash script that backs up a directory into a dated tar.gz archive.", False),
    ("Implement a linked list in C with insert, delete and print functions.", False),
    ("Write a Python class for a bank account with deposit, withdraw and balance history.", False),
    ("How do I reverse a git commit that was already pushed? Give the commands.", False),
    ("Write a TypeScript interface for a blog post and a function that sorts posts by date.", False),
    ("Write a C++ function that computes the n-th Fibonacci number with memoization.", False),
    ("Explain big-O notation with examples in Python.", False),
    ("Write a Python script that counts word frequencies in a text file and prints the 20 most common.", False),
    ("Scrivi un esempio di API REST in Flask per gestire una lista di cose da fare.", False),
    ("Spiega la differenza tra lista e tupla in Python con esempi.", False),
    ("Quanto fa 17 × 23? Mostra il procedimento.", True),
]


def tokenize(text, path):
    subprocess.run([os.path.join(ROOT, "build", "llama-dump.exe"), "-m", MODEL + ".gguf", "-p", text, "--raw",
                    "--tokens", "--tokens-out", path], check=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=320)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "gemma4-draft-vocab.txt"))
    ap.add_argument("--keep", type=int, default=65536)
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()
    tmp = tempfile.mkdtemp()
    counts = collections.Counter()
    total = 0
    for i, (prompt, think) in enumerate(PROMPTS):
        text = "<|turn>user\n" + prompt + "<turn|>\n<|turn>model\n"
        if not think:
            text += "<|channel>thought\n<channel|>"
        ids, gen = os.path.join(tmp, f"p{i}.txt"), os.path.join(tmp, f"g{i}.txt")
        tokenize(text, ids)
        cmd = [os.path.join(ROOT, "build", "psl.exe"), "-m", MODEL + ".psw", "--tokens-file", ids, "-n", str(args.n),
               "--text", "-t", str(args.threads), "--ctx", "4096", "--ids-out", gen]
        if os.path.exists(HEAD):
            cmd += ["--mtp", HEAD]
        subprocess.run(cmd, check=True, capture_output=True)
        with open(gen) as f:
            toks = [int(x) for x in f.read().split()]
        counts.update(toks)
        total += len(toks)
        print(f"{i + 1}/{len(PROMPTS)}: {len(toks)} tokens, {len(counts)} distinct so far", flush=True)
    ranked = sorted(counts, key=lambda t: (-counts[t], t))
    seen = set(ranked)
    ranked += [t for t in range(N_VOCAB) if t not in seen][:max(0, args.keep - len(ranked))]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="\n") as f:
        f.write("\n".join(str(t) for t in ranked[:args.keep]) + "\n")
    print(f"{total} generated tokens, {len(counts)} distinct; wrote {min(args.keep, len(ranked))} ids to {args.out}")


if __name__ == "__main__":
    main()
