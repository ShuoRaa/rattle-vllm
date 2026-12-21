"""Run on the server host with the optional OpenAI client installed."""
from openai import OpenAI, BadRequestError

client = OpenAI(base_url="http://127.0.0.1:18039/v1", api_key="local", max_retries=0, timeout=120)
model = client.models.list().data[0].id
assert model == "Qwen4-35B-A3B-FP8"
messages = [{"role": "user", "content": "What is 2+2? Answer with only the number."}]
args = dict(model=model, temperature=0, max_tokens=6, messages=messages)
reply = client.chat.completions.create(**args)
assert reply.choices[0].message.content == "4", reply
assert reply.choices[0].finish_reason == "stop"
stream = client.chat.completions.create(**args, stream=True, stream_options={"include_usage": True})
events = list(stream)
assert "".join(c.choices[0].delta.content or "" for c in events) == "4"
assert events[-1].usage == reply.usage
messages += [{"role": "assistant", "content": "4"},
             {"role": "user", "content": "Add one. Reply with just the number."}]
reply = client.chat.completions.create(**args)
assert reply.choices[0].message.content.strip() == "5", reply
try:
    client.chat.completions.create(**args, tools=[{"type":"function","function":{"name":"demo"}}])
except BadRequestError:
    pass
else:
    raise AssertionError("Unsupported tool request was accepted")
print("Model listing, buffered, streaming and multi-turn chat passed")
