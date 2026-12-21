"""Run with an available CUDA device and both executables built."""
import subprocess

requests = ["32", "10 Once upon a time", "16 Once upon a tree",
            "40 " + "x"*60, "8 " + "x"*19 + "y", "1 " + "x"*510, "32"]
data = "".join(q + "\n" for q in requests).encode()
reference = subprocess.check_output(["./engine"], input=data, timeout=30)
worker = subprocess.Popen(["./stories-cuda"], stdout=subprocess.PIPE)
try:
    if worker.stdout.readline() != b"ready\n":
        raise RuntimeError("CUDA worker failed to start")
    result = subprocess.check_output(["./engine", "--cuda"], input=data, timeout=30)
    if worker.wait(timeout=5) or result != reference:
        raise AssertionError((result, reference))
    print("CPU and CUDA outputs match on", len(requests), "requests")
finally:
    worker.kill()
    worker.wait()
