"""Create an offline tensor offset index for a trusted Qwen4 FP8 checkpoint."""
import json
import math
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
config = json.loads((root / "config.json").read_bytes())
text = config["text_config"]
if (text["model_type"], text["num_hidden_layers"], text["hidden_size"],
    text["num_experts"], text["vocab_size"], config["quantization_config"]["weight_block_size"]) != (
        "qwen4_moe_text", 40, 2048, 256, 248320, [128, 128]):
    raise ValueError("expected Qwen4-35B-A3B-FP8")
mapping = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
seen = set()
for name in sorted(set(mapping.values())):
    if pathlib.Path(name).name != name:
        raise ValueError(name)
    path = root / name
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n <= 100_000_000:
            raise ValueError(name)
        tensors = json.loads(f.read(n))
    for key, data in tensors.items():
        if not key.startswith("model.language_model.") and key != "lm_head.weight":
            continue
        start, end = data["data_offsets"]
        dtype = data["dtype"]
        size = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "I64": 8}[dtype]
        shape = data["shape"]
        if (key in seen or mapping[key] != name or not 0 <= start < end <= path.stat().st_size - n - 8
                or end - start != size * math.prod(shape)):
            raise ValueError(key)
        seen.add(key)
        print(key.removeprefix("model.language_model."), name, start + n + 8, dtype,
              shape[0], math.prod(shape[1:]))
if seen != {k for k in mapping if k.startswith("model.language_model.") or k == "lm_head.weight"}:
    raise ValueError("missing text tensors")
