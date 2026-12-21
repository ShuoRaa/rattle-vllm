"""Check the batched PLE lookup against separate worker reads and projections."""
from array import array
import random
import socket
import struct
import sys

assert sys.byteorder == "little"
rng = random.Random(2055)


def call(key, values, count, arg):
    key = key.encode()
    header = struct.pack("<4I", len(key), len(values), count, arg)
    sock.sendall(header + key + array("f", values).tobytes())
    return struct.unpack(f"<{count}f", reader.read(count*4))


with socket.create_connection(("127.0.0.1", 18038), timeout=60) as sock, sock.makefile("rb") as reader:
    indices, keys, values = [], [], []
    for j in range(32):
        embedding = []
        for i in range(16):
            shard = (j*16+i) % 128
            row = rng.randrange(1250000)
            indices.extend((shard, row))
            name = f"layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
            embedding.extend(call(name, [], 128, row))
        keys.extend(call("layers.1.ple.key_proj.weight", embedding, 8192, 1))
        values.extend(call("layers.1.ple.value_proj.weight", embedding, 2048, 1))
    for width in (1, 7, 32):
        actual = call("@ple.rows", indices[:32*width], 10240*width, width)
        assert actual == tuple(keys[:8192*width]+values[:2048*width])
print("PLE projections match separate reads across all 128 shards")
