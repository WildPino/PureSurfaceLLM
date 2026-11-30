# Kaggle script kernel: Phase 1 task evals on 2x T4 with llama.cpp CUDA.
#
# CONFIG is injected by tools/kaggle_job.py at push time. Steps:
#   1. build llama.cpp (CUDA, sm_75) in /tmp, unless a prebuilt binary is mounted as a dataset;
#   2. clone this repo for eval/harness.py;
#   3. for each model: download the GGUF, start llama-server, run the harness, stop the server;
#   4. leave results in /kaggle/working/results (jsonl per task + summary.jsonl).

import glob
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

CONFIG = json.loads(r"""__CONFIG__""")

WORK = "/kaggle/working"
RESULTS = os.path.join(WORK, "results")
os.makedirs(RESULTS, exist_ok=True)


def sh(cmd, check=True):
    print("$ " + cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check)


def log_event(**kw):
    kw["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(RESULTS, "events.jsonl"), "a") as f:
        f.write(json.dumps(kw) + "\n")
    print("EVENT " + json.dumps(kw), flush=True)


sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh("nproc; free -g; df -h /tmp /kaggle/working | tail -2", check=False)

# ---------------------------------------------------------------- deps
sh(f"{sys.executable} -m pip install -q 'lm-eval[ifeval]' math-verify huggingface_hub hf_transfer")
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

# ---------------------------------------------------------------- llama.cpp
server_bin = None
for cand in glob.glob("/kaggle/input/**/llama-server", recursive=True):
    server_bin = cand
    break
if server_bin:
    sh(f"chmod +x {os.path.dirname(server_bin)}/*", check=False)
    log_event(stage="llama.cpp", source="prebuilt", path=server_bin)
else:
    t0 = time.time()
    sh(f"git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp")
    sh("cd /tmp/llama.cpp && git log -1 --format='%h %cd'")
    # Kaggle images do not always expose the CUDA toolkit in a way CMake's FindCUDAToolkit
    # resolves (CUDA::cuda_driver missing). Locate nvcc and libcuda (real or stub) explicitly.
    nvccs = sorted(glob.glob("/usr/local/cuda*/bin/nvcc")) or [shutil.which("nvcc") or ""]
    nvcc = nvccs[-1]
    cuda_root = os.path.dirname(os.path.dirname(nvcc)) if nvcc else "/usr/local/cuda"
    os.environ["PATH"] = os.path.join(cuda_root, "bin") + ":" + os.environ["PATH"]
    libcuda = None
    for pat in ["/usr/lib/x86_64-linux-gnu/libcuda.so*", "/usr/lib64-nvidia/libcuda.so*", "/usr/lib64/libcuda.so*",
                f"{cuda_root}/lib64/stubs/libcuda.so", f"{cuda_root}/targets/x86_64-linux/lib/stubs/libcuda.so",
                "/usr/local/cuda*/**/stubs/libcuda.so"]:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            libcuda = hits[0]
            break
    if not libcuda:
        found = subprocess.run("ldconfig -p | grep -o '/.*libcuda\\.so[.0-9]*' | head -1; "
                               "find / -name 'libcuda.so*' -not -path '/proc/*' 2>/dev/null | head -3",
                               shell=True, capture_output=True, text=True).stdout.split()
        libcuda = found[0] if found else None
    log_event(stage="cuda-detect", nvcc=nvcc, cuda_root=cuda_root, libcuda=libcuda)
    extra = f"-DCMAKE_CUDA_COMPILER={nvcc} -DCUDAToolkit_ROOT={cuda_root} " if nvcc else ""
    if libcuda:
        extra += f"-DCUDA_cuda_driver_LIBRARY={libcuda} "
    else:
        # No driver library at build time: skip the direct libcuda link (VMM pool off, legacy pool on).
        extra += "-DGGML_CUDA_NO_VMM=ON "
    sh("cd /tmp/llama.cpp && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 "
       f"-DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release {extra}> /tmp/cmake.log 2>&1 "
       "|| (tail -40 /tmp/cmake.log; false)")
    sh("cd /tmp/llama.cpp && cmake --build build -j4 --target llama-server llama-bench > /tmp/build.log 2>&1 "
       "|| (tail -50 /tmp/build.log; false)")
    server_bin = "/tmp/llama.cpp/build/bin/llama-server"
    os.makedirs(os.path.join(WORK, "llama-bin"), exist_ok=True)
    for f in glob.glob("/tmp/llama.cpp/build/bin/*"):
        if os.path.basename(f) in ("llama-server", "llama-bench") or f.endswith(".so"):
            shutil.copy(f, os.path.join(WORK, "llama-bin"))
    log_event(stage="llama.cpp", source="built", seconds=round(time.time() - t0))

# ---------------------------------------------------------------- harness
sh(f"git clone -q --depth 1 {CONFIG['repo']} /tmp/psl")
sys.path.insert(0, "/tmp/psl/eval")
import harness  # noqa: E402

from huggingface_hub import hf_hub_download  # noqa: E402


def wait_health(port, proc, timeout=1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5)
    return False


for m in CONFIG["models"]:
    tag = m["tag"]
    try:
        t0 = time.time()
        path = hf_hub_download(m["repo"], m["file"], local_dir="/tmp/models")
        log_event(stage="download", model=tag, seconds=round(time.time() - t0),
                  gb=round(os.path.getsize(path) / 1e9, 2))

        slots = m.get("slots", CONFIG.get("slots", 8))
        ctx = slots * m.get("ctx_per_slot", CONFIG.get("ctx_per_slot", 16384))
        cmd = [server_bin, "-m", path, "-ngl", "99", "-c", str(ctx), "-np", str(slots), "-fa", "on",
               "--jinja", "--host", "127.0.0.1", "--port", "8080", "--no-webui"] + m.get("extra_args", [])
        logf = open(f"/tmp/server-{tag}.log", "w")
        print("$ " + " ".join(cmd), flush=True)
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
        t0 = time.time()
        if not wait_health(8080, proc):
            logf.close()
            tail = open(f"/tmp/server-{tag}.log").read()[-3000:]
            log_event(stage="server", model=tag, ok=False, log_tail=tail)
            proc.kill()
            continue
        log_event(stage="server", model=tag, ok=True, load_seconds=round(time.time() - t0), ctx=ctx, slots=slots)

        counts = CONFIG["tasks"]
        for task, n in counts.items():
            harness.run_task("http://127.0.0.1:8080", m["family"], tag, task, int(n), slots, RESULTS,
                             CONFIG.get("max_tokens"))
        proc.terminate()
        proc.wait(timeout=60)
        logf.close()
        shutil.copy(f"/tmp/server-{tag}.log", os.path.join(RESULTS, f"server-{tag}.log"))
    except Exception as e:  # noqa: BLE001
        log_event(stage="model", model=tag, ok=False, error=repr(e))
    finally:
        for f in glob.glob("/tmp/models/*.gguf"):
            os.remove(f)

log_event(stage="done")
