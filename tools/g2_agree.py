"""Top-1 agreement between runs (gate G2).

Reads the per-position lines printed by tools/llama-dump and psl ("pos N token T -> argmax A (L) margin M ...") and
compares the argmax of each run with the first (reference) run, over all positions and over the positions where the
reference is not close to a tie (margin between its top two logits above a threshold).

  python tools/g2_agree.py ref/g2-llama-fa.txt ref/g2-llama-nofa.txt ref/g2-psl.txt
"""

import re
import sys

LINE = re.compile(r"^pos (\d+) token (-?\d+) -> argmax (\d+) \((-?[\d.]+)\) margin ([\d.]+)")


def load(path):
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = LINE.match(line)
        if m:
            out[int(m.group(1))] = (int(m.group(3)), float(m.group(5)))
    return out


def main(paths):
    ref = load(paths[0])
    print(f"reference {paths[0]}: {len(ref)} positions")
    for p in paths[1:]:
        run = load(p)
        common = sorted(set(ref) & set(run))
        if not common:
            print(f"{p}: no positions in common")
            continue
        agree = sum(ref[i][0] == run[i][0] for i in common)
        parts = [f"all {agree}/{len(common)} = {agree / len(common):.4f}"]
        for th in (0.5, 1.0, 2.0):
            sel = [i for i in common if ref[i][1] > th]
            if sel:
                a = sum(ref[i][0] == run[i][0] for i in sel)
                parts.append(f"margin>{th}: {a}/{len(sel)} = {a / len(sel):.4f}")
        print(f"{p}: " + "; ".join(parts))
        bad = [i for i in common if ref[i][0] != run[i][0]]
        if bad:
            print("  disagreements (pos: ref margin): " + ", ".join(f"{i}: {ref[i][1]:.2f}" for i in bad[:20]))


if __name__ == "__main__":
    main(sys.argv[1:])
