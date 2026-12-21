"""Pack the checkpoint's byte vocabulary for the Rattle HTTP decoder."""
import base64
from pathlib import Path
import sys

pieces = {}
for line in (Path(sys.argv[1]) / "tiktoken.model").read_bytes().splitlines():
    data, rank = line.split()
    pieces[int(rank)] = base64.b64decode(data, validate=True)
if set(pieces) != set(range(248044)):
    raise ValueError("unexpected Qwen4 vocabulary")
with open("vocab.bin", "wb") as out:
    for rank in range(len(pieces)):
        piece = pieces[rank]
        out.write(len(piece).to_bytes(4, "little") + piece)

# Store ordered byte-BPE rules and Unicode classes for the native runtime.
import json
import struct
import unicodedata

source = Path(sys.argv[1]) / "tokenizer-compat" / "tokenizer.json"
model = json.loads(source.read_bytes())["model"]
vocab = model["vocab"]
byte_ids = {data[0]: rank for rank, data in pieces.items() if len(data) == 1}
rules = []
for order, merge in enumerate(model["merges"]):
    a, b = merge.split() if isinstance(merge, str) else merge
    left, right, result = vocab[a], vocab[b], vocab[a+b]
    if pieces[left]+pieces[right] != pieces[result]:
        raise ValueError("tokenizer and vocabulary disagree")
    rules.append((left, right, order, result))
with open("merges.bin", "wb") as out:
    for i in range(256):
        out.write(struct.pack("<I", byte_ids[i]))
    for rule in sorted(rules):
        out.write(struct.pack("<4I", *rule))

def category(c):
    if c in "\r\n":
        return 5
    if c.isspace():
        return 4
    return {"L": 1, "M": 2, "N": 3}.get(unicodedata.category(c)[0], 0)

Path("classes.bin").write_bytes(bytes(category(chr(i)) for i in range(0x110000)))
