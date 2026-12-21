"""Exercise sparse attention with a known suffix on a running local Qwen4 endpoint."""
import argparse
import json
from time import monotonic
from urllib.request import urlopen

parser = argparse.ArgumentParser()
parser.add_argument("--input-tokens", type=int, default=2055)
parser.add_argument("--timeout", type=int, default=800)
args = parser.parse_args()
if not 5 <= args.input_tokens <= 1048575:
    parser.error("input length must fit the checkpoint plus one decode position")
suffix = [760, 6511, 314, 9338, 369]
payload = {"prompt": [220] * (args.input_tokens-len(suffix)) + suffix, "max_tokens": 2}
start = monotonic()
with urlopen("http://127.0.0.1:18039/v1/completions",
             json.dumps(payload).encode(), timeout=args.timeout) as r:
    result = json.load(r)
print(json.dumps({"elapsed_seconds": monotonic()-start, "result": result}, indent=2))
if result["usage"]["prompt_tokens"] != args.input_tokens:
    raise ValueError("wrong prompt token count")
if not result["choices"][0]["text"].startswith(" Paris"):
    raise ValueError("unexpected continuation")
