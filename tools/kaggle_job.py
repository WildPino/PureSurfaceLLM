"""Push, monitor and fetch Phase 1 Kaggle jobs.

Credentials stay outside the repo. Either:
  - PSL_KAGGLE_ACCOUNTS points at a folder with one sub-folder per account (each holding kaggle.json),
    and the job file names the account in its "account" field; or
  - PSL_KAGGLE_DIR points directly at a folder containing kaggle.json.

  python tools/kaggle_job.py push   jobs/phase1-pilot.json
  python tools/kaggle_job.py status jobs/phase1-pilot.json
  python tools/kaggle_job.py output jobs/phase1-pilot.json   # downloads into bench/kaggle/<slug>/
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


CFG_DIR = None


def select_account(job):
    global CFG_DIR
    root = os.environ.get("PSL_KAGGLE_ACCOUNTS")
    if root and job.get("account"):
        CFG_DIR = os.path.join(root, job["account"])
    else:
        CFG_DIR = os.environ.get("PSL_KAGGLE_DIR")
    if not CFG_DIR or not os.path.exists(os.path.join(CFG_DIR, "kaggle.json")):
        sys.exit("set PSL_KAGGLE_ACCOUNTS (+ job 'account') or PSL_KAGGLE_DIR to a folder with kaggle.json")


def kaggle(*args, capture=False):
    cfg = CFG_DIR
    neutral = os.path.join(os.environ.get("LOCALAPPDATA", tempfile.gettempdir()), "psl-kaggle-home")
    os.makedirs(neutral, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY")}
    env.update(KAGGLE_CONFIG_DIR=cfg, HOME=neutral, USERPROFILE=neutral, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, "-m", "kaggle.cli", *args]
    r = subprocess.run(cmd, env=env, capture_output=capture, text=True, encoding="utf-8", errors="replace")
    if capture:
        return r.returncode, r.stdout + r.stderr
    return r.returncode, ""


def username():
    with open(os.path.join(CFG_DIR, "kaggle.json")) as f:
        return json.load(f)["username"]


def load_job(path):
    with open(path) as f:
        job = json.load(f)
    select_account(job)
    job["id"] = f"{username()}/{job['slug']}"
    return job


def push(job):
    with open(os.path.join(ROOT, "kaggle", job["script"]), encoding="utf-8") as f:
        src = f.read().replace("__CONFIG__", json.dumps(job["config"]))
    d = tempfile.mkdtemp(prefix="psl-kaggle-")
    code = os.path.basename(job["script"])
    with open(os.path.join(d, code), "w", encoding="utf-8") as f:
        f.write(src)
    meta = {
        "id": job["id"], "title": job["slug"], "code_file": code, "language": "python",
        "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
        "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": job.get("datasets", []), "competition_sources": [],
        # Earlier kernels of the same account (e.g. one whose output holds a llama-bin build), by slug.
        "kernel_sources": [k if "/" in k else f"{username()}/{k}" for k in job.get("kernel_sources", [])],
    }
    with open(os.path.join(d, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    rc, out = kaggle("kernels", "push", "-p", d, capture=True)
    print(out)
    shutil.rmtree(d, ignore_errors=True)
    return rc


def main():
    cmd, path = sys.argv[1], sys.argv[2]
    job = load_job(path)
    if cmd == "push":
        sys.exit(push(job))
    if cmd == "status":
        rc, out = kaggle("kernels", "status", job["id"], capture=True)
        print(out.strip())
        sys.exit(rc)
    if cmd == "output":
        dest = os.path.join(ROOT, "bench", "kaggle", job["slug"])
        os.makedirs(dest, exist_ok=True)
        rc, out = kaggle("kernels", "output", job["id"], "-p", dest, "-o", capture=True)
        print(out[-2000:])
        sys.exit(rc)
    sys.exit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
