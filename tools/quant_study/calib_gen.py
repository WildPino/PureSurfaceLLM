"""Generates the chat part of the calibration corpus: the model answers calib_prompts.txt with thinking on, through a
running psl server, and the conversations are written in Gemma 4's chat markup as the server would format them with
keep_reasoning (so that the statistics see the reasoning, the answer and the markup).

  python calib_gen.py http://127.0.0.1:8091 calib_prompts.txt chats.jsonl         # generate (resumes)
  python calib_gen.py --format calib_prompts.txt chats.jsonl chats.txt             # the prompts still in the list

The formatted file holds the conversations separated by a line "\\x00"; calib_stats.py tokenizes each separately.
"""
import json
import os
import sys
import time
import urllib.request


def read_prompts(path):
    return [l.rstrip("\n").replace("\\n", "\n") for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#")]


def generate(url, prompts_path, out_path, max_tokens=2048):
    prompts = read_prompts(prompts_path)
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["prompt"] for l in open(out_path, encoding="utf-8")}
    with open(out_path, "a", encoding="utf-8") as out:
        for i, p in enumerate(prompts):
            if p in done:
                continue
            body = {"model": "gemma4", "messages": [{"role": "user", "content": p}], "max_tokens": max_tokens,
                    "seed": i, "chat_template_kwargs": {"enable_thinking": True}}
            req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=3600) as r:
                res = json.loads(r.read())
            msg = res["choices"][0]["message"]
            rec = {"prompt": p, "reasoning": msg.get("reasoning_content") or "", "content": msg.get("content") or "",
                   "finish": res["choices"][0].get("finish_reason"), "tokens": res.get("usage", {}).get(
                       "completion_tokens")}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{i + 1}/{len(prompts)} {rec['tokens']} tokens {time.time() - t0:.0f} s {rec['finish']}", flush=True)


def fmt(rec):
    s = "<|turn>system\n<|think|>\n<turn|>\n<|turn>user\n" + rec["prompt"] + "<turn|>\n<|turn>model\n"
    s += "<|channel>thought\n" + rec["reasoning"] + "<channel|>" + rec["content"] + "<turn|>\n"
    return s


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "--format":
        wanted = set(read_prompts(sys.argv[2]))
        recs = [r for r in map(json.loads, open(sys.argv[3], encoding="utf-8")) if r["prompt"] in wanted]
        print(f"{len(recs)} conversations")
        with open(sys.argv[4], "w", encoding="utf-8", newline="\n") as f:
            f.write("\n\x00\n".join(fmt(r) for r in recs))
    else:
        generate(sys.argv[1], sys.argv[2], sys.argv[3])
