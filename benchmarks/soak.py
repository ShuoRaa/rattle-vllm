"""Run against a local Qwen4 server. Validate every response against cold text."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import time
from urllib.request import urlopen

parser = argparse.ArgumentParser()
parser.add_argument("--requests", type=int, default=100)
parser.add_argument("--clients", type=int, default=8)
parser.add_argument("--port", type=int, default=18039)
parser.add_argument("--prompts", type=Path, help="UTF-8 file, one prompt per nonempty line")
parser.add_argument("--output-tokens", type=int, default=2)
args = parser.parse_args()
if min(args.requests, args.clients, args.output_tokens) < 1:
    parser.error("all workload dimensions must be positive")
prompts = [f"The capital of {country} is" for country in
           ("France", "Japan", "Italy", "Germany", "China", "Canada", "Spain", "Brazil")]
if args.prompts:
    prompts = [line for line in args.prompts.read_text(encoding="utf-8").splitlines() if line]
    if not prompts:
        parser.error("empty prompt file")
url = f"http://127.0.0.1:{args.port}/v1/completions"

def request(prompt, stream):
    payload = dict(prompt=prompt, max_tokens=args.output_tokens, temperature=0, stream=stream)
    with urlopen(url, json.dumps(payload).encode(), timeout=900) as r:
        if not stream:
            body = json.load(r)
            choice = body["choices"][0]
            return choice["text"], choice["finish_reason"], body["usage"]
        pieces = []
        for line in r:
            if not line.strip():
                continue
            if line.strip() == b"data: [DONE]":
                break
            event = json.loads(line.removeprefix(b"data: "))
            pieces.append(event["choices"][0]["text"])
        else:
            raise ValueError("missing stream terminator")
        return "".join(pieces), event["choices"][0]["finish_reason"], event["usage"]

reference = [request(p, False) for p in prompts]

def trial(i):
    start = time.monotonic()
    index = i % len(prompts)
    try:
        reply = request(prompts[index], bool(i % 2))
        if reply != reference[index]:
            raise ValueError("cold output mismatch")
        return time.monotonic()-start, reply[2]["completion_tokens"], None
    except Exception as error:
        return time.monotonic()-start, 0, type(error).__name__

start = time.monotonic()
with ThreadPoolExecutor(args.clients) as pool:
    rows = list(pool.map(trial, range(args.requests)))
elapsed = time.monotonic()-start
times = sorted(row[0] for row in rows)
failures = {i: row[2] for i,row in enumerate(rows) if row[2]}
print(json.dumps(dict(requests=len(rows), clients=args.clients, failures=failures,
                      elapsed_seconds=elapsed, output_tokens_per_second=sum(r[1] for r in rows)/elapsed,
                      p50_seconds=statistics.median(times), p95_seconds=times[(95*len(times)-1)//100],
                      p99_seconds=times[(99*len(times)-1)//100], max_seconds=max(times)), indent=2))
raise SystemExit(bool(failures))
