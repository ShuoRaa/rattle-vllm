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
