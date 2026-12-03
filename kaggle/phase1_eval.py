# Kaggle script kernel: Phase 1 task evals on 2x T4 with llama.cpp CUDA.
#
# CONFIG is injected by tools/kaggle_job.py at push time. Steps:
#   1. build llama.cpp (CUDA, sm_75) in /tmp from CONFIG["llama_repo"]/["llama_branch"], unless a prebuilt
#      llama-bin folder is mounted (dataset or an earlier kernel's output, via "kernel_sources");
#   2. clone this repo for eval/harness.py;
#   3. for each model: download the GGUF (and rebuild a local mix from it, see build_mix), start llama-server, run
#      the harness, stop the server;
#   4. leave results in /kaggle/working/results (jsonl per task + summary.jsonl).

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

CONFIG = json.loads(r"""__CONFIG__""")
T_START = time.time()
# Kaggle stops GPU sessions at 12 h; stop starting new items well before that so the outputs get saved.
DEADLINE = T_START + 3600 * float(CONFIG.get("deadline_hours", 10.5))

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
LLAMA_REPO = CONFIG.get("llama_repo", "https://github.com/ggml-org/llama.cpp")
LLAMA_BRANCH = CONFIG.get("llama_branch", "")
server_bin = None
for cand in glob.glob("/kaggle/input/**/llama-bin/llama-server", recursive=True):
    # /kaggle/input is read-only and kernel outputs lose the exec bit: copy, chmod, point the loader at it.
    shutil.copytree(os.path.dirname(cand), "/tmp/llama-bin", dirs_exist_ok=True)
    sh("chmod +x /tmp/llama-bin/*")
    os.environ["LD_LIBRARY_PATH"] = "/tmp/llama-bin:" + os.environ.get("LD_LIBRARY_PATH", "")
    # Older outputs hold only the unversioned libX.so files: recreate the soname links the loader asks for.
    sh("cd /tmp/llama-bin && for i in 1 2 3; do ldd llama-server *.so | grep -o 'lib[^ ]*[.]so[.][0-9.]* => not found' "
       "| cut -d' ' -f1 | sort -u | while read n; do ln -sf \"${n%%.so.*}.so\" \"$n\"; done; done; "
       "ldd llama-server | grep 'not found' || echo 'all libraries resolved'")
    server_bin = "/tmp/llama-bin/llama-server"
    log_event(stage="llama.cpp", source="prebuilt", path=cand)
    break
if not server_bin:
    t0 = time.time()
    branch = f"-b {LLAMA_BRANCH} " if LLAMA_BRANCH else ""
    sh(f"git clone -q --depth 1 {branch}{LLAMA_REPO} /tmp/llama.cpp")
    commit = subprocess.run("cd /tmp/llama.cpp && git log -1 --format='%h %cI'", shell=True,
                            capture_output=True, text=True).stdout.strip()
    log_event(stage="llama.cpp-src", repo=LLAMA_REPO, branch=LLAMA_BRANCH or "default", commit=commit)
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
        if os.path.basename(f) in ("llama-server", "llama-bench"):
            shutil.copy(f, os.path.join(WORK, "llama-bin"))
    # the shared libraries, wherever the build put them (ik_llama.cpp leaves some outside bin/)
    for f in glob.glob("/tmp/llama.cpp/build/**/*.so*", recursive=True):
        if os.path.isfile(f):
            shutil.copy(f, os.path.join(WORK, "llama-bin"))
    log_event(stage="llama.cpp", source="built", seconds=round(time.time() - t0))

# ---------------------------------------------------------------- resume
# Per-task results of earlier kernels mounted via "kernel_sources": the harness skips what they already
# answered and retries what failed.
if CONFIG.get("resume"):
    for f in glob.glob("/kaggle/input/**/results/*__*.jsonl", recursive=True):
        dst = os.path.join(RESULTS, os.path.basename(f))
        if not os.path.exists(dst):
            shutil.copy(f, dst)
            log_event(stage="resume", file=f)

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


def build_mix(base, m):
    """A model entry with "donor": the hub file is the base, and the tensors named by the entry come from a GGUF in
    an attached dataset (tools/gguf_swap_experts.py); the result's sha256 must equal the local file's."""
    t0 = time.time()
    donor = glob.glob(f"/kaggle/input/**/{m['donor']}", recursive=True)[0]
    gguf_py = "/tmp/llama.cpp/gguf-py"
    if not os.path.exists(os.path.join(gguf_py, "gguf", "constants.py")) or \
            "IQ2_KS" not in open(os.path.join(gguf_py, "gguf", "constants.py")).read():
        sh(f"git clone -q --depth 1 {CONFIG.get('gguf_py_repo', 'https://github.com/ikawrakow/ik_llama.cpp')} /tmp/ggufpy")
        gguf_py = "/tmp/ggufpy/gguf-py"
    out = os.path.join("/tmp/models", m["mix_file"])
    sh(f"PYTHONPATH={gguf_py} {sys.executable} /tmp/psl/tools/gguf_swap_experts.py {base} {donor} {out} "
       f"--pattern {m.get('pattern', 'ffn_gate_up_exps')} --only-type {m.get('only_type', 'IQ2_XS')}")
    os.remove(base)
    check(out, m.get("sha256"), "mix", m["tag"], t0)
    if m.get("q6k"):  # the IQ2 tensors rewritten exactly as Q6_K, for an engine without the IQ2 types
        t0 = time.time()
        q6k = out[:-len(".gguf")] + "-q6k.gguf"
        sh(f"PYTHONPATH={gguf_py} {sys.executable} /tmp/psl/tools/iq2_to_q6k.py {out} {q6k}")
        os.remove(out)
        out = q6k
        check(out, m.get("sha256_q6k"), "q6k", m["tag"], t0)
    return out


def check(path, want, stage, tag, t0):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(64 << 20), b""):
            h.update(chunk)
    ok = h.hexdigest() == (want or h.hexdigest())
    log_event(stage=stage, model=tag, seconds=round(time.time() - t0), sha256=h.hexdigest(), ok=ok)
    if not ok:
        raise RuntimeError(f"{path} differs from the local file")


for m in CONFIG["models"]:
    tag = m["tag"]
    try:
        t0 = time.time()
        path = hf_hub_download(m["repo"], m["file"], local_dir="/tmp/models")
        log_event(stage="download", model=tag, seconds=round(time.time() - t0),
                  gb=round(os.path.getsize(path) / 1e9, 2))
        if m.get("donor"):
            path = build_mix(path, m)

        want = m.get("slots", CONFIG.get("slots", 8))
        per_slot = m.get("ctx_per_slot", CONFIG.get("ctx_per_slot", 16384))
        proc = None
        for slots in dict.fromkeys([want, max(1, want // 2)]):  # halve the slots if the KV cache does not fit
            ctx = slots * per_slot
            cmd = [server_bin, "-m", path, "-ngl", "99", "-c", str(ctx), "-np", str(slots), "-fa", "on",
                   "--jinja", "--host", "127.0.0.1", "--port", "8080"] + CONFIG.get("server_flags", ["--no-webui"])                 + m.get("extra_args", [])
            logf = open(f"/tmp/server-{tag}.log", "w")
            print("$ " + " ".join(cmd), flush=True)
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
            t0 = time.time()
            if wait_health(8080, proc):
                break
            logf.close()
            tail = open(f"/tmp/server-{tag}.log").read()[-3000:]
            log_event(stage="server", model=tag, ok=False, slots=slots, log_tail=tail)
            proc.kill()
            proc.wait()
            proc = None
        if proc is None:
            continue
        vram = subprocess.run("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader",
                              shell=True, capture_output=True, text=True).stdout.strip().splitlines()
        log_event(stage="server", model=tag, ok=True, load_seconds=round(time.time() - t0), ctx=ctx, slots=slots,
                  vram=vram)

        counts = CONFIG["tasks"]
        for task, n in counts.items():
            if time.time() > DEADLINE:
                log_event(stage="deadline", model=tag, skipped_task=task)
                continue
            harness.run_task("http://127.0.0.1:8080", m["family"], tag, task, int(n), slots, RESULTS,
                             CONFIG.get("max_tokens"), deadline=DEADLINE)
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
