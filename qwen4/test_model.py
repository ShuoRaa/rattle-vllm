"""Short text smoke checks on real weights. Run from the qwen4 directory."""
import base64
import pathlib
import subprocess
import sys

model = pathlib.Path(sys.argv[1])
vocab = {}
for line in (model / "tiktoken.model").read_bytes().splitlines():
    piece, rank = line.split()
    vocab[base64.b64decode(piece)] = int(rank)
decode = {rank: piece for piece, rank in vocab.items()}

for country, city in [(b" France", b" Paris"), (b" Japan", b" Tokyo"), (b" Italy", b" Rome")]:
    prompt = [b"The", b" capital", b" of", country, b" is"]
    worker = subprocess.Popen(["./matrix", model, "tensors.idx"], stdout=subprocess.PIPE)
    try:
        if worker.stdout.readline() != b"ready\n":
            raise RuntimeError("matrix worker failed")
        output = subprocess.check_output(
            ["./qwen", "2", *(str(vocab[p]) for p in prompt)], timeout=180)
        tokens = list(map(int, output.split()))
        text = b"".join(decode[t] for t in tokens)
        print((b"".join(prompt) + text).decode(), flush=True)
        if worker.wait(timeout=10) or len(tokens) != 2 or decode[tokens[0]] != city:
            raise AssertionError((country, tokens))
    finally:
        worker.kill()
        worker.wait()
        worker.stdout.close()
