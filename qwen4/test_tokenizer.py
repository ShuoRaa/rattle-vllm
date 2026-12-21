"""Offline differential test. Only this reference check needs tokenizers."""
import json
import random
import subprocess
import sys
from pathlib import Path
from tokenizers import Tokenizer

reference = Tokenizer.from_file(str(Path(sys.argv[1]) / "tokenizer-compat/tokenizer.json"))
cases = ["", "The capital of France is", "你好，世界！", "世界👋🌏", "a\u0301e\u0301",
         "He's gone. DON'T we? I'LL see.", "こんにちは\n\n  12", "x"*4097, " "*3072,
         "def f(x):\r\n    return x ** 2", "  عربي বাংলা 안녕 １２٣", "👩‍💻🔥"]
rng = random.Random(47)
alphabet = " abcDEF0123!?.,\n\t\r'汉字你好книга👩🍊𝒳あん１２\u0301"
cases += ["".join(rng.choices(alphabet, k=rng.randrange(1, 90))) for _ in range(300)]
for start in range(0,len(cases),32):
    batch = cases[start:start+32]
    lines = subprocess.check_output(["./rattlevllm", "tokenize", *batch], timeout=20).splitlines()
    assert len(lines) == len(batch)
    for text, row in zip(batch, lines):
        ids = reference.encode(text, add_special_tokens=False).ids
        assert json.loads(row) == ids, (text, row[:300], ids[:40])
print(len(cases), "ordinary-text inputs match checkpoint tokenizer")
