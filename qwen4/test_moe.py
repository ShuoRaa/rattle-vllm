"""Compare grouped experts to the worker's independent matrix commands."""
from array import array
import math
import random
import socket
import struct
import sys

assert sys.byteorder == "little"
rng = random.Random(941)
D = 2048


def call(name, values, count, width):
    name = name.encode()
    header = struct.pack("<4I", len(name), len(values), count, width)
    sock.sendall(header + name + array("f", values).tobytes())
    return struct.unpack(f"<{count}f", reader.read(count*4))


def f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def bf16(v):
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    rounded = (bits + 32767 + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def expert(name, x):
    up = call("@gate:"+name, x, 512, 1)
    down = call(name+".down_proj.weight", list(map(bf16, up)), D, 1)
    return list(map(bf16, down))


def check(layer, ids):
    prefix = f"layers.{layer}.mlp"
    x = [f32(rng.uniform(-1, 1)) for _ in range(D)]
    y = expert(prefix+".shared_expert", x)
    gate = call(prefix+".shared_expert_gate.weight", list(map(bf16, x)), 1, 1)[0]
    sigmoid = f32(1/f32(1+f32(math.exp(-bf16(gate)))))
    y = [f32(v*sigmoid) for v in y]
    routes = []
    for j, index in enumerate(ids):
        weight = 8-j
        routes += [index, weight]
        values = expert(f"{prefix}.experts.{index}", x)
        y = [f32(a+f32(f32(v*weight)/36)) for a, v in zip(y, values)]
    return x, routes, y


with socket.create_connection(("127.0.0.1", 18038), timeout=60) as sock, sock.makefile("rb") as reader:
    for layer in (0, 39):
        cases = [check(layer, ids) for ids in
                 ([255, 4, 17, 6, 0, 1, 3, 2], list(range(0, 16, 2)))]
        for batch in (cases, cases[::-1], cases[1:], cases*4, cases*16):
            inputs = sum((r[0] for r in batch), []) + sum((r[1] for r in batch), []) + [36]*len(batch)
            expected = sum((r[2] for r in batch), [])
            actual = call(f"@experts:layers.{layer}.mlp", inputs, len(expected), len(batch))
            assert tuple(expected) == actual, max(abs(a-b) for a,b in zip(expected, actual))
print("Grouped expert outputs exactly match scalar projections")
