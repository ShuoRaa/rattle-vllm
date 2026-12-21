"""Compare streamed and buffered completions on an idle loopback server."""
import json
from urllib.request import urlopen

url = "http://127.0.0.1:18039/v1/completions"
payload = {"prompt": [760, 6511, 314, 9338, 369], "max_tokens": 3}
with urlopen(url, json.dumps(payload).encode(), timeout=90) as response:
    cold = json.load(response)

payload.update(stream=True, stream_options={"include_usage": True})
with urlopen(url, json.dumps(payload).encode(), timeout=90) as response:
    assert response.headers.get_content_type() == "text/event-stream"
    lines = [line.strip() for line in response if line.strip()]

assert lines.pop() == b"data: [DONE]"
events = [json.loads(line.removeprefix(b"data: ")) for line in lines]
assert len({event["id"] for event in events}) == 1
assert len(events) == 4
assert all(event["choices"][0]["finish_reason"] is None for event in events[:-1])
assert events[-1]["choices"][0]["finish_reason"] == cold["choices"][0]["finish_reason"]
assert events[-1]["usage"] == cold["usage"]
assert "".join(event["choices"][0]["text"] for event in events) == cold["choices"][0]["text"]
print("Streamed text, finish reason and usage match buffered completion")
