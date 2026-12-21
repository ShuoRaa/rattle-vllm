"""Measure two compilers on the same Qwen4 source and a shared CUDA build.

Run from the repository root after preparing qwen4/matrix and tensors.idx.
No server should be using the helper port. Keep both devices otherwise idle.
"""
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile
import time

root = Path("qwen4").resolve()
model = Path(os.environ["MODEL"]).resolve()
rattle = Path(os.environ["RATTLE_DIR"]).resolve()
rustc = os.getenv("RUSTC", "rustc")
libs = "core,os,access,heap,global,alloc,std"
env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", QWEN_TP="2",
           QWEN_CACHE_MIB="3072", QWEN_EXPERT_MIB="16384")
report = {
    "rustc": subprocess.check_output([rustc, "--version"], text=True).strip(),
    "rattle": subprocess.check_output(["git", "-C", rattle, "rev-parse", "HEAD"], text=True).strip(),
    "gpu_ids": [0, 1], "tp": 2, "expert_mib_per_device": 16384,
    "dense_mib_per_device": 3072,
    "inputs": [760, 6511, 314, 9338, 369], "max_tokens": 3,
}
samples = {name: {"build_ms": [], "request_ms": []} for name in ("rattle", "rust")}
report["samples"] = samples

def timed(command, cwd):
    then = time.monotonic_ns()
    output = subprocess.check_output(command, cwd=cwd, timeout=180, env=env)
    return (time.monotonic_ns()-then)/1e6, output

with tempfile.TemporaryDirectory() as tmp:
    for trial in range(6):
        for name in list(samples)[::1 if trial % 2 == 0 else -1]:
            folder = Path(tmp)/f"{name}-{trial}"
            folder.mkdir()
            for f in root.glob("*.rt"):
                if name == "rust":
                    (folder/f.with_suffix(".rs").name).write_text(
                        f.read_text().replace("#![dialect(Rust)]\n", ""))
                else:
                    shutil.copy(f, folder)
            exe = folder/"rattlevllm"
            if name == "rust":
                cmd = [rustc, "--edition=2021", "-O", "main.rs", "-o", exe]
            else:
                cmd = [rattle/"build/rattle", "build", "-O3", "--unproved",
                       "--crate-name", "rattlevllm", "--output", exe, "--library-crates", libs]
                cmd.extend(f"{lib}={rattle}/bazel-bin/library/{lib}/{lib}.rti" for lib in libs.split(","))
                cmd.append(f"rattlevllm={folder}/main.rt,core,std")
            build_ms, _ = timed(cmd, folder)
            samples[name]["build_ms"].append(build_ms)
            samples[name]["binary_bytes"] = exe.stat().st_size
            timed([exe, "--test-index"], folder)
            with subprocess.Popen([root/"matrix", model, root/"tensors.idx"],
                                  stdout=subprocess.PIPE, env=env) as worker:
                try:
                    if worker.stdout.readline() != b"ready\n":
                        raise RuntimeError("CUDA startup failed")
                    ms, stdout = timed([exe, str(report["max_tokens"]),
                                        *map(str, report["inputs"])], folder)
                    if worker.wait(timeout=10) or stdout != b"11751\n13\n561\n":
                        raise ValueError((name, stdout))
                    samples[name]["request_ms"].append(ms)
                finally:
                    worker.kill()
for sample in samples.values():
    for key in ("build_ms", "request_ms"):
        sample["median_"+key] = median(sample[key])
print(json.dumps(report, indent=2))
