"""Task-quality harness for Phase 1 (model choice).

Talks to a running llama-server (OpenAI-style /v1/chat/completions) and scores the
final answer only (the reasoning trace, if any, is kept for token accounting).

Tasks (all automatically scored):
  mmlu_pro   TIGER-Lab/MMLU-Pro, stratified sample per category, multiple choice A-J
  math500    HuggingFaceH4/MATH-500, \\boxed{} answer, checked with math-verify
  aime25     AIME 2025 (30 problems), integer answer
  humaneval  openai/openai_humaneval, code executed against the tests (subprocess, timeout)
  ifeval     google/IFEval, strict prompt-level accuracy via lm-eval's checker

Usage:
  python harness.py --server http://127.0.0.1:8080 --model-tag qwen9b-q4km \
      --family qwen --tasks mmlu_pro,math500 --n mmlu_pro=140,math500=100 --out results/
"""

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

SEED = 1234

# ---------------------------------------------------------------- sampling per family
# Recommended settings from the model cards (thinking mode).
SAMPLING = {
    "qwen": dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0),
    "gemma": dict(temperature=1.0, top_p=0.95, top_k=64, min_p=0.0),
}
SYSTEM = {
    "qwen": None,             # thinking is on by default in the template
    "gemma": "<|think|>",     # Gemma 4 enables thinking via the system prompt
}


# ---------------------------------------------------------------- server I/O
def chat(server, family, user, max_tokens, seed):
    msgs = []
    if SYSTEM[family]:
        msgs.append({"role": "system", "content": SYSTEM[family]})
    msgs.append({"role": "user", "content": user})
    body = dict(messages=msgs, max_tokens=max_tokens, seed=seed, **SAMPLING[family])
    req = urllib.request.Request(server + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    # Long enough for a full 30k-token answer at a few t/s per slot (slow backends, e.g. Bonsai on a T4).
    with urllib.request.urlopen(req, timeout=4 * 3600) as r:
        resp = json.loads(r.read())
    dt = time.time() - t0
    ch = resp["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    # Fallback if the server left the reasoning inline.
    if not reasoning and "</think>" in content:
        reasoning, content = content.split("</think>", 1)
    usage = resp.get("usage", {})
    timings = resp.get("timings", {})
    return dict(content=content.strip(), reasoning_chars=len(reasoning), reasoning_tail=reasoning[-1500:],
                finish=ch.get("finish_reason"), completion_tokens=usage.get("completion_tokens"),
                prompt_tokens=usage.get("prompt_tokens"), seconds=dt,
                decode_tps=timings.get("predicted_per_second"))


# ---------------------------------------------------------------- tasks
def load_mmlu_pro(n):
    from datasets import load_dataset
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat = {}
    for ex in ds:
        by_cat.setdefault(ex["category"], []).append(ex)
    rng = random.Random(SEED)
    cats = sorted(by_cat)
    per = max(1, n // len(cats))
    items = []
    for c in cats:
        for ex in rng.sample(by_cat[c], min(per, len(by_cat[c]))):
            letters = "ABCDEFGHIJ"[: len(ex["options"])]
            opts = "\n".join(f"{l}. {o}" for l, o in zip(letters, ex["options"]))
            prompt = (f"{ex['question']}\n\n{opts}\n\nThink step by step, then give the final answer on the "
                      f"last line in the form 'Answer: X' where X is the option letter.")
            items.append(dict(id=f"mmlu_pro/{ex['question_id']}", prompt=prompt, gold=ex["answer"],
                              meta=dict(category=c)))
    return items


def score_mc(content, gold):
    m = re.findall(r"[Aa]nswer[\s*:：]*\(?\s*([A-J])\b", content)
    if not m:
        m = re.findall(r"\\boxed\{\s*(?:\\text\{)?\(?([A-J])\)?\}?\s*\}", content)
    return bool(m) and m[-1].upper() == gold, (m[-1] if m else None)


def load_math500(n):
    from datasets import load_dataset
    ds = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    rng = random.Random(SEED)
    items = []
    for ex in rng.sample(ds, min(n, len(ds))):
        prompt = (f"{ex['problem']}\n\nReason step by step and put the final answer within \\boxed{{}}.")
        items.append(dict(id=f"math500/{ex['unique_id']}", prompt=prompt, gold=ex["answer"],
                          meta=dict(level=ex.get("level"), subject=ex.get("subject"))))
    return items


def score_math(content, gold):
    # math_verify's default timeout uses SIGALRM, which raises outside the main thread; the
    # harness scores from worker threads, so disable it (inputs are short, no runaway parses).
    from math_verify import parse, verify
    try:
        g = parse("$" + gold + "$", parsing_timeout=None)
        p = parse(content, parsing_timeout=None)
        return bool(verify(g, p, timeout_seconds=None)), (str(p[-1]) if p else None)
    except Exception as e:  # noqa: BLE001
        return False, f"parse-error: {e}"


AIME_SOURCES = [("math-ai/aime25", "test", "problem", "answer"),
                ("opencompass/AIME2025", "test", "question", "answer"),
                ("yentinglin/aime_2025", "train", "problem", "answer")]


def load_aime25(n):
    from datasets import load_dataset
    last = None
    for repo, split, qk, ak in AIME_SOURCES:
        try:
            ds = load_dataset(repo, split=split) if repo != "opencompass/AIME2025" else \
                load_dataset(repo, "AIME2025-I", split=split)
            items = []
            for i, ex in enumerate(ds):
                prompt = (f"{ex[qk]}\n\nReason step by step. The answer is an integer between 0 and 999; "
                          f"put it within \\boxed{{}}.")
                items.append(dict(id=f"aime25/{i}", prompt=prompt, gold=str(ex[ak]).strip(), meta={"src": repo}))
            return items[:n]
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"no AIME 2025 source available: {last}")


def score_int(content, gold):
    m = re.findall(r"\\boxed\{\s*([0-9]{1,3})\s*\}", content)
    if not m:
        m = re.findall(r"\b([0-9]{1,3})\b", content[-200:])
    return bool(m) and int(m[-1]) == int(gold), (m[-1] if m else None)


def load_humaneval(n):
    from datasets import load_dataset
    ds = list(load_dataset("openai/openai_humaneval", split="test"))
    rng = random.Random(SEED)
    items = []
    for ex in rng.sample(ds, min(n, len(ds))):
        prompt = ("Complete the following Python function. Return the complete function (with the signature "
                  "and any imports it needs) in a single ```python code block.\n\n```python\n"
                  f"{ex['prompt']}```")
        items.append(dict(id=ex["task_id"], prompt=prompt,
                          gold=dict(prompt=ex["prompt"], test=ex["test"], entry=ex["entry_point"]), meta={}))
    return items


def score_code(content, gold):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", content, re.S)
    code = max(blocks, key=len) if blocks else content
    if f"def {gold['entry']}" not in code:
        code = gold["prompt"] + code
    program = code + "\n\n" + gold["test"] + f"\n\ncheck({gold['entry']})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(program)
        path = f.name
    try:
        r = subprocess.run([sys.executable, "-I", path], capture_output=True, timeout=20)
        return r.returncode == 0, ("ok" if r.returncode == 0 else r.stderr.decode(errors="replace")[-300:])
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        os.unlink(path)


def load_ifeval(n):
    from datasets import load_dataset
    ds = list(load_dataset("google/IFEval", split="train"))
    rng = random.Random(SEED)
    items = []
    for ex in rng.sample(ds, min(n, len(ds))):
        items.append(dict(id=f"ifeval/{ex['key']}", prompt=ex["prompt"], gold=ex, meta={}))
    return items


def score_ifeval(content, gold):
    from lm_eval.tasks.ifeval.utils import process_results
    r = process_results(gold, [content])
    return bool(r["prompt_level_strict_acc"]), r


# Budgets sit just under the 32k context the device targets: accuracy at any smaller budget B is then
# recovered offline as "correct and completion_tokens <= B" (the sampled sequence up to B is the same).
TASKS = {
    "mmlu_pro": (load_mmlu_pro, score_mc, 30720),
    "math500": (load_math500, score_math, 30720),
    "aime25": (load_aime25, score_int, 30720),
    "humaneval": (load_humaneval, score_code, 16384),
    "ifeval": (load_ifeval, score_ifeval, 16384),
}


# ---------------------------------------------------------------- runner
def run_task(server, family, tag, task, n, workers, out_dir, max_tokens_override=None, deadline=None):
    """Run one task with resume. Items not started before `deadline` (epoch seconds) are skipped and
    left out of the jsonl, so a later run with the same out_dir picks them up."""
    loader, scorer, max_tokens = TASKS[task]
    if max_tokens_override:
        max_tokens = max_tokens_override
    items = loader(n)
    out_path = os.path.join(out_dir, f"{tag}__{task}.jsonl")
    done = {}
    if os.path.exists(out_path):  # resume; items that failed (e.g. client timeout) are retried
        for line in open(out_path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("finish") != "error":
                done[r["id"]] = r
        with open(out_path, "w", encoding="utf-8") as f:
            for r in done.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    todo = [it for it in items if it["id"] not in done]
    print(f"[{tag}] {task}: {len(items)} items, {len(done)} cached, max_tokens={max_tokens}", flush=True)

    def one(it):
        if deadline and time.time() > deadline:
            return None
        try:
            r = chat(server, family, it["prompt"], max_tokens, SEED)
            ok, detail = scorer(r["content"], it["gold"])
        except Exception as e:  # noqa: BLE001
            r, ok, detail = dict(content="", finish="error", completion_tokens=0, seconds=0), False, repr(e)
        return dict(id=it["id"], task=task, model=tag, correct=ok, detail=str(detail)[:500], meta=it["meta"],
                    gold=it["gold"] if isinstance(it["gold"], str) else None,
                    finish=r.get("finish"), completion_tokens=r.get("completion_tokens"),
                    prompt_tokens=r.get("prompt_tokens"), seconds=r.get("seconds"),
                    reasoning_chars=r.get("reasoning_chars"), decode_tps=r.get("decode_tps"),
                    content=r.get("content", "")[-4000:], reasoning_tail=r.get("reasoning_tail", ""))

    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as f, cf.ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(one, todo)):
            if res is None:
                continue
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()
            done[res["id"]] = res
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    rows = [done[it["id"]] for it in items if it["id"] in done]
    pending = len(items) - len(rows)
    acc = sum(r["correct"] for r in rows) / max(1, len(rows))
    toks = sum((r["completion_tokens"] or 0) for r in rows)
    trunc = sum(r["finish"] == "length" for r in rows)
    errs = sum(r["finish"] == "error" for r in rows)
    wall = time.time() - t0
    summary = dict(model=tag, task=task, n=len(rows), pending=pending, accuracy=round(acc, 4), completion_tokens=toks,
                   truncated=trunc, errors=errs, wall_seconds=round(wall),
                   agg_tokens_per_s=round(toks / wall, 1) if todo and wall > 0 else None)
    print("  " + json.dumps(summary), flush=True)
    with open(os.path.join(out_dir, "summary.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--family", choices=sorted(SAMPLING), required=True)
    ap.add_argument("--tasks", default="mmlu_pro,math500,aime25,humaneval,ifeval")
    ap.add_argument("--n", default="", help="per-task counts, e.g. mmlu_pro=140,math500=100")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    counts = dict(kv.split("=") for kv in a.n.split(",") if kv)
    for t in a.tasks.split(","):
        run_task(a.server, a.family, a.model_tag, t, int(counts.get(t, 10**6)), a.workers, a.out, a.max_tokens)


if __name__ == "__main__":
    main()
