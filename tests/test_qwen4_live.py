"""Run against an idle Qwen4 instance with four slots, using unittest discovery."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import unittest
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.probe import complete


class Qwen4(unittest.TestCase):
    def test_mixed_batch(self):
        cases = [(9338, " Paris"), (6124, " Tokyo"), (14898, " Rome"), (9564, " Berlin")]
        prompts = [[760, 6511, 314, token, 369] for token, _ in cases]
        cold = [complete(18039, p, 2) for p in prompts]
        for text, (_, city) in zip(cold, cases):
            self.assertTrue(text.startswith(city), text)
        with ThreadPoolExecutor(4) as clients:
            results = list(clients.map(lambda p: complete(18039, p, 2), prompts*3))
        self.assertEqual(results, cold*3)
        with urlopen("http://127.0.0.1:18039/metrics", timeout=10) as response:
            metrics = dict(line.split() for line in response.read().decode().splitlines())
        for key in ("rattle_kv_used", "rattle_kv_reserved", "rattle_active", "rattle_pending"):
            self.assertEqual(metrics[key], "0")


if __name__ == "__main__":
    unittest.main()
