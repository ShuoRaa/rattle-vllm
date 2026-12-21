"""Text/ID HTTP parity on an idle Qwen4 endpoint."""
import json
import subprocess
from urllib.error import HTTPError
from urllib.request import urlopen

base = "http://127.0.0.1:18039"

def complete(prompt, ascii_only=True):
    body = json.dumps({"prompt": prompt, "max_tokens": 2}, ensure_ascii=ascii_only).encode()
    with urlopen(base + "/v1/completions", body, timeout=90) as reply:
        result = json.load(reply)
        return result["usage"], result["choices"]

for value in ["The capital of France is", '你好，"世界"🌏\n']:
    ids = json.loads(subprocess.check_output(["./rattlevllm", "tokenize", value]))
    expected = complete(ids)
    assert complete(value) == complete(value, False) == expected
    assert expected[0]["prompt_tokens"] == len(ids)
for value in ["", "\ud800", "\udc00", "\ud800x"]:
    try:
        complete(value)
    except HTTPError as error:
        assert error.code == 400
    else:
        raise AssertionError(repr(value))
with urlopen(base + "/metrics", timeout=10) as response:
    counts = dict(line.split() for line in response.read().decode().splitlines())
assert int(counts["rattle_completed_total"]) >= 6
assert counts["rattle_active"] == counts["rattle_pending"] == "0"
print("Raw UTF-8, JSON escapes and token IDs agree. Invalid inputs rejected.")
