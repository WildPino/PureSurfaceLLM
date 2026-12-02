"""Build a token sequence for gate G2 from a greedy run: the prompt ids followed by the generated ids.

The generated ids are the argmax printed on each "pos N token T -> argmax A ..." line of a psl or llama-dump run, from
the last prompt position on. The result (comma-separated ids) is then fed to both engines with --tokens-file /
--tokens-in, so that they are compared on the same text, position by position.

  python tools/g2_sequence.py ref/g2gen-prompt.txt ref/g2gen-psl-gen.txt ref/g2gen-seq.txt
"""

import re
import sys


def main():
    prompt_path, run_path, out_path = sys.argv[1:4]
    prompt = [int(x) for x in open(prompt_path).read().split(",") if x.strip()]
    argmax = {}
    for line in open(run_path, encoding="utf-8", errors="replace"):
        m = re.match(r"pos (\d+) token (\d+) -> argmax (\d+)", line)
        if m:
            argmax[int(m.group(1))] = int(m.group(3))
    seq = list(prompt)
    pos = len(prompt) - 1
    while pos in argmax:
        seq.append(argmax[pos])
        pos += 1
    with open(out_path, "w") as f:
        f.write(",".join(str(t) for t in seq))
    print(f"{out_path}: {len(prompt)} prompt + {len(seq) - len(prompt)} generated tokens")


if __name__ == "__main__":
    main()
