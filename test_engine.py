"""Black-box tests. Only this test driver needs Python."""
import json
import socket
import subprocess
import time
import unittest
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def cli(*prompts):
    result = subprocess.run(
        ["./engine"], input="".join(p + "\n" for p in prompts),
        text=True, capture_output=True, check=True, timeout=30,
    )
    return result.stdout.splitlines()


def post(prompt, n=16):
    data = json.dumps(dict(model="stories260K", prompt=prompt, max_tokens=n),
                      ensure_ascii=False).encode()
    req = Request("http://127.0.0.1:8036/v1/completions", data=data,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=15) as response:
        result = json.load(response)
        result["peak"] = int(response.headers["X-Rattle-Peak-Batch"])
        return result


class EngineTest(unittest.TestCase):
    def test_golden(self):
        self.assertEqual(cli("32"), [
            '1 32 0 "Once upon a time, there was a little girl named Lily. '
            'She loved to play outside in the park. One"'
        ])

    def test_reuse(self):
        a = "10 Once upon a time"
        b = "10 Once upon a tree"
        rows = cli(a, b, a, a)
        for prompt, row in zip([a,b,a,a], rows):
            self.assertEqual(row.split(" ",3)[3], cli(prompt)[0].split(" ",3)[3])
        self.assertEqual(int(rows[0].split()[2]), 0)
        self.assertGreater(int(rows[1].split()[2]), 0)
        self.assertEqual(int(rows[-1].split()[2]), 4)

    def test_page_recycling(self):
        # BOS and the leading space precede one token per x.
        lengths = [510, 15, 14, 16, 47, 31, 30, 32, 510]
        requests = ["1 " + "x" * n for n in lengths]
        rows = cli(*requests)
        self.assertEqual(len(rows), len(requests))
        previous = 0
        for n, request, row in zip(lengths, requests, rows):
            count, generated, cached, text = row.split(" ", 3)
            self.assertEqual(int(count), n + 2)
            self.assertEqual(int(cached), min(previous, n + 1))
            self.assertEqual((generated, text), tuple(cli(request)[0].split(" ", 3)[1::2]))
            previous = n + 2
        self.assertEqual(cli("2 " + "x" * 510), ["error"])

    def test_bounds(self):
        self.assertEqual(cli("0", "513", "512 Once", "2 "+"x"*1025), ["error"]*4)

    @contextmanager
    def server(self):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1",8036)) == 0:
                self.fail("Port 8036 is already in use")
        proc = subprocess.Popen(["./engine", "--serve"])
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    self.fail("Engine stopped during startup")
                with socket.socket() as probe:
                    if probe.connect_ex(("127.0.0.1",8036)) == 0:
                        break
                time.sleep(.02)
            yield
        finally:
            proc.terminate()
            proc.wait(timeout=5)

    def test_continuous_batch(self):
        with self.server(), ThreadPoolExecutor(1) as pool:
            long = pool.submit(post, "x" * 510, 1)
            for _ in range(50):
                if post("Once", 1)["peak"] == 2:
                    break
                self.assertFalse(long.done())
            else:
                self.fail("No overlapping batch observed")
            self.assertEqual(post("Lily", 1)["peak"], 2)
            self.assertFalse(long.done())
            self.assertEqual(long.result()["peak"], 2)

    def test_live_prefix_fork(self):
        parent = "x" * 460
        branches = ["x" * 19 + "y", "x" * 30 + "z", "x" * 14 + "q"]
        expected = [cli("8 " + p)[0].split(" ", 3)[3] for p in branches]
        cold = cli("40 " + parent)[0].split(" ", 3)[3]
        with self.server(), ThreadPoolExecutor(1) as pool:
            long = pool.submit(post, parent, 40)
            # Wait for the parent to prefill enough tokens to fork a partial page.
            for _ in range(30):
                branch = post(branches[0], 8)
                cached = branch["usage"]["prompt_tokens_details"]["cached_tokens"]
                if cached == 21 and branch["peak"] == 2:
                    break
                # Evict the short request's prefix before probing again.
                post("Lily", 1)
            else:
                self.fail("No live partial-page prefix hit")
            results = [branch, post(branches[1], 8), post(branches[2], 8)]
            for result, count, text in zip(results, [21, 32, 16], expected):
                self.assertEqual(result["peak"], 2)
                self.assertEqual(result["usage"]["prompt_tokens_details"]["cached_tokens"], count)
                self.assertEqual(result["choices"][0]["text"], json.loads(text))
            self.assertEqual(long.result()["choices"][0]["text"], json.loads(cold))

    def test_http(self):
        with self.server():
            a = post("Once upon a time",10)
            self.assertEqual(a["choices"][0]["text"],", there was a little girl named Lily")
            b = post("Once upon a time",10)
            self.assertEqual(b["usage"]["prompt_tokens_details"]["cached_tokens"],4)
            prompts = ['The little dog', 'He said "hello"', 'Lily', 'A cat', 'x'*79, 'y'*48]*4
            with ThreadPoolExecutor(4) as pool:
                got = list(pool.map(post,prompts))
            for prompt, row in zip(prompts,got):
                cold = cli("16 "+prompt)[0].split(" ",3)[3]
                self.assertEqual(row["choices"][0]["text"],json.loads(cold))
            with self.assertRaises(HTTPError) as err:
                post("oversized",513)
            self.assertEqual(err.exception.code,400)
            self.assertEqual(post("",1)["choices"][0]["text"],"Once")



if __name__ == "__main__":
    unittest.main()
