"""Compare independent Rust token outputs with CPU CLI text for known prompt IDs."""
import os
from pathlib import Path
import struct
import subprocess
import tempfile

data = Path("tok512.bin").read_bytes()
pieces = []
offset = 4
for i in range(512):
    length, = struct.unpack_from("<I", data, offset+4)
    offset += 8
    pieces.append(data[offset:offset+length])
    offset += length
for i in range(3, 259):
    pieces[i] = bytes([i-3])

cases = [(n, "", [1]) for n in (1, 8, 16, 32, 64, 128)]
cases += [(min(16, 511-n), "x"*n, [1, pieces.index(b" ", 259)] + [pieces.index(b"x", 259)]*n)
          for n in (1, 13, 14, 15, 31, 63, 510)]
with tempfile.TemporaryDirectory() as tmp:
    binary = Path(tmp)/"reference"
    subprocess.run([os.getenv("RUSTC", "rustc"), "--edition=2021", "-O",
                    "benchmarks/reference.rs", "-o", binary], check=True)
    requests = "".join(" ".join(map(str, [n]+ids))+"\n" for n, _, ids in cases)
    rows = subprocess.check_output([binary], input=requests, text=True, timeout=60).splitlines()
    if len(rows) != len(cases):
        raise AssertionError(rows)
    for (n, prompt, ids), row in zip(cases, rows):
        generated = list(map(int, row.split()))
        text = b"".join(pieces[i] for i in generated)
        if not prompt:
            text = text.removeprefix(b" ")
        actual = subprocess.check_output(["./engine"], input=f"{n} {prompt}\n".encode(), timeout=15)
        expected = f'{len(ids)} {len(generated)} 0 "'.encode() + text.replace(
            b'\\', b'\\\\').replace(b'"', b'\\"').replace(b'\n', b'\\n') + b'"\n'
        if expected != actual:
            raise AssertionError((expected, actual))
    print(len(rows), "independent Rust reference cases passed")
