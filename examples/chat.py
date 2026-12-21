"""Stream one local Qwen4 chat response with the Python standard library."""
import json
import sys
from urllib.request import Request, urlopen

prompt = " ".join(sys.argv[1:]) or "What is 2+2? Answer with only the number."
payload = dict(model="Qwen4-35B-A3B-FP8", temperature=0, stream=True,
               messages=[dict(role="user", content=prompt)], max_tokens=32)
request = Request("http://127.0.0.1:18039/v1/chat/completions",
                  json.dumps(payload).encode(), {"Content-Type": "application/json"})
with urlopen(request, timeout=300) as response:
    for line in response:
        if line.strip() == b"data: [DONE]":
            print()
            break
        if line.startswith(b"data: "):
            event = json.loads(line[6:])
            for choice in event["choices"]:
                print(choice["delta"].get("content") or "", end="", flush=True)
    else:
        raise RuntimeError("response stream ended before DONE")
