"""Capture deterministic completion samples from either local engine."""
import argparse
import json
from urllib.request import Request, urlopen


def complete(port, prompt, count):
    data = dict(model="Qwen4-35B-A3B-FP8", prompt=prompt, max_tokens=count, temperature=0)
    req = Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps(data).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=900) as response:
        body = json.load(response)
    return body["choices"][0]["text"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18039)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    for _ in range(args.repeat):
        for token in (9338, 6124, 14898, 9564):
            prompt = [760, 6511, 314, token, 369]
            print(json.dumps(dict(prompt=prompt, text=complete(args.port, prompt, 2))), flush=True)
