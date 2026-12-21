"""Run on an otherwise idle local server with two or more slots."""
import json
from urllib.error import HTTPError
from urllib.request import urlopen

base = "http://127.0.0.1:18039"

def metrics():
    with urlopen(base + "/metrics", timeout=15) as response:
        return {k: int(v) for k, v in (line.split() for line in response.read().decode().splitlines())}

def submit(n, limit):
    payload = dict(prompt=[220]*(n-5)+[760,6511,314,9338,369],
                   max_tokens=limit, temperature=0, stream=True)
    return urlopen(base + "/v1/completions", json.dumps(payload).encode(), timeout=120)

def rejected(n, limit, status):
    try:
        submit(n, limit).close()
    except HTTPError as error:
        assert error.code == status and "GPU KV" in json.load(error)["error"]["message"]
    else:
        raise AssertionError("request exceeded page budget")

initial = metrics()
tokens = initial["rattle_kv_pages"]*16
assert 64 <= tokens < 1048576 and initial["rattle_capacity"] >= 2
rejected(5, tokens, 413)
with submit(33, 2) as stream:
    rejected(5, tokens-4, 503)
    assert b" Paris" in stream.read()
for length in (15, 16, 17, 31, 32):
    with submit(length, 2) as stream:
        assert b" Paris" in stream.read()
    after = metrics()
    assert after["rattle_kv_reserved"] == after["rattle_kv_used"] == 0
assert after["rattle_kv_rejected_total"] == initial["rattle_kv_rejected_total"]+2
assert after["rattle_kv_peak"] >= 3
print("KV admission, boundary crossing and reuse passed")
