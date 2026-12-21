"""Compare two compilers on the same Stories260K code. Run from the repo root."""
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
import time

root = Path.cwd()
rustc = os.environ.get("RUSTC", "rustc")
rattle = Path(os.environ["RATTLE_DIR"])
cpu = int(os.environ.get("CPU", min(os.sched_getaffinity(0))))
report = {
    "cpu": next(x.split(":")[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                if x.startswith("model name")),
    "core": cpu,
    "rustc": subprocess.check_output([rustc, "--version"], text=True).strip(),
    "rattle": subprocess.check_output(["git", "-C", rattle, "rev-parse", "HEAD"], text=True).strip(),
    "samples": {},
    "flags": {"rattle": "-O3 --unproved", "rust": "-O", "rattle_dev": "--unproved"},
}
clock = time.perf_counter_ns

def sample(name, metric, start):
    report["samples"].setdefault(name, {}).setdefault(metric, []).append((clock()-start)/1e6)

def order(i):
    names = ["rattle", "rust", "rattle_dev"]
    j = i % 3
    return names[j:] + names[:j]

with tempfile.TemporaryDirectory() as tmp:
    paths = {key: Path(tmp)/key for key in order(0)}
    for name, folder in paths.items():
        folder.mkdir()
        for path in root.glob("*.rt"):
            if name == "rust":
                (folder/path.with_suffix(".rs").name).write_text(
                    path.read_text().replace("#![dialect(Rust)]\n", ""))
            else:
                shutil.copy(path, folder)
    dev = Path(tmp)/"dev.sh"
    dev.write_text((root/"build.sh").read_text().replace(" -O3 ", " "))
    commands = {"rattle_dev": ["bash", str(dev)], "rattle": ["bash", str(root/"build.sh")],
                "rust": [rustc, "--edition=2021", "-O", "engine.rs", "-o", "engine"]}
    report["binary_bytes"] = {}
    for i in range(6):
        for name in order(i):
            folder = paths[name]
            # Remove any compiler-produced objects or side files as well.
            for artifact in folder.iterdir():
                if artifact.suffix not in (".rs", ".rt"):
                    if artifact.is_dir():
                        shutil.rmtree(artifact)
                    else:
                        artifact.unlink()
            start = clock()
            subprocess.run(commands[name], cwd=folder, check=True)
            sample(name, "build_ms", start)
            report["binary_bytes"][name] = (folder/"engine").stat().st_size
    os.sched_setaffinity(0, {cpu})
    expected = {}
    for i in range(12):
        for name in order(i):
            start = clock()
            with subprocess.Popen([paths[name]/"engine"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE) as proc:
                for metric, request in [("launch_to_one_ms", b"1"), ("decode_32_ms", b"32"),
                                        ("prefill_256_ms", b"1 " + b"x"*254),
                                        ("prefix_hit_ms", b"1 " + b"x"*254)]:
                    if metric != "launch_to_one_ms":
                        start = clock()
                    proc.stdin.write(request+b"\n")
                    proc.stdin.flush()
                    row = proc.stdout.readline()
                    sample(name, metric, start)
                    if not row or row.startswith(b"error") or expected.setdefault(metric, row) != row:
                        raise ValueError((name, metric, row))
                proc.stdin.close()
                if proc.wait(timeout=10):
                    raise RuntimeError(name)
    report["outputs"] = {k: v.decode().strip() for k,v in expected.items()}
    report["medians_ms"] = {name: {k: statistics.median(v) for k,v in samples.items()}
                            for name,samples in report["samples"].items()}
    print(json.dumps(report, indent=2))
