"""Exercise a live Qwen4 server with at least two slots on the same host."""
from concurrent.futures import ThreadPoolExecutor
import json
import time
from urllib.request import urlopen

def complete(country, padding=0):
    ids = [220]*padding + [760,6511,314,country,369]
    data = json.dumps({"prompt": ids, "max_tokens": 2, "temperature": 0}).encode()
    with urlopen("http://127.0.0.1:18039/v1/completions", data, timeout=120) as r:
        body = json.load(r)
        assert body["usage"]["prompt_tokens"] == len(ids)
        return body["choices"][0]["text"], int(r.headers["X-Rattle-Peak-Batch"])

cold = [complete(country)[0] for country in (6124,14898)]
with ThreadPoolExecutor(1) as pool:
    long = pool.submit(complete,9338,128)
    time.sleep(.25)
    for country, expected in zip((6124,14898),cold):
        result,width = complete(country)
        assert result == expected and width >= 2 and not long.done(), (result,width)
    text,width = long.result()
    assert text.startswith(" Paris") and width >= 2, (text,width)
print("Two short completions matched cold output and finished during the long prompt")
