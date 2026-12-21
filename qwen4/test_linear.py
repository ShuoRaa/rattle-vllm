"""Run against a fresh CUDA worker with no API process on this host."""
from array import array
import math
import random
import socket
import struct
import sys

assert sys.byteorder == "little"
rng = random.Random(73)
rows = [[rng.uniform(-1, 1) for _ in range(2048)] for _ in range(12)]


def call(key, values, count, arg):
    data = array("f", values).tobytes()
    sock.sendall(struct.pack("<4I", len(key), len(values), count, arg) + key + data)
    buf = reader.read(count * 4)
    assert len(buf) == count * 4
    return struct.unpack(f"<{count}f", buf)


def step(layer, records):
    values = [x for lane, pos, index in records for x in (lane, pos)]
    for lane, pos, index in records:
        values.extend(rows[index])
    return call(b"@linear.rows", values, len(records)*2048, layer)


with socket.create_connection(("127.0.0.1", 18038), timeout=60) as sock, sock.makefile("rb") as reader:
    assert call(b"@linear.init", [], 1, 2) == (1.0,)
    for layer in (0, 1, 38):
        serial = [step(layer, [(0, i, i)]) for i in range(12)]
        assert all(math.isfinite(x) for row in serial for x in row)
        assert any(serial[0]) and serial[0] != serial[1]
        # Reuse a dirty lane, interleave a second one, then compact the batch.
        records = [(0, 0, 0), (1, 0, 0), (1, 1, 1), (0, 1, 1)]
        assert step(layer, records) == serial[0]*2 + serial[1]*2
        assert step(layer, [(1, i, i) for i in range(2, 10)]) == sum(serial[2:10], ())
        assert step(layer, [(0, 2, 2), (1, 10, 10)]) == serial[2] + serial[10]
        assert step(layer, [(1, 0, 0)]) == serial[0]
print("Linear recurrence agrees across serial, batched, interleaved and reused slots")
