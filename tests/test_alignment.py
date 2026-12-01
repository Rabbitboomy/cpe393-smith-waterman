"""Run with: python -m unittest discover -s tests -v. CUDA tests run if built."""
import csv
import itertools
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def reference(a, b):
    """Independent, full-matrix Smith-Waterman oracle for small test cases."""
    h = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            h[i][j] = max(0, h[i - 1][j - 1] + (2 if x.upper() == y.upper() else -1),
                          h[i - 1][j] - 2, h[i][j - 1] - 2)
    return max(map(max, h))


class AlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="sw_tests_")
        cls.work = Path(cls.temp.name)
        cxx = shutil.which(os.environ.get("CXX", "g++"))
        if not cxx:
            raise unittest.SkipTest("g++ (or CXX) is required for host tests")
        cls.cpu = cls.work / "sw_cpu.exe"
        cls.tile = cls.work / "tiled_host.exe"
        shared = [cxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Iinclude", "-Isrc/cpu"]
        subprocess.run(shared + ["src/cpu/main_cpu.cpp", "src/cpu/cpu_sw.cpp",
                                  "src/cpu/cpu_traceback.cpp", "-o", str(cls.cpu)], cwd=ROOT, check=True)
        subprocess.run(shared + ["tests/tiled_host.cpp", "-o", str(cls.tile)], cwd=ROOT, check=True)
        small = ["".join(s) for n in range(1, 5) for s in itertools.product("AC", repeat=n)]
        cls.pairs = list(itertools.product(small, repeat=2))
        rng = random.Random(393)
        for n, m in [(1, 513), (513, 1), (31, 32), (127, 129), (255, 256), (256, 257),
                     (257, 511), (511, 513), (513, 257), (513, 769)]:
            for _ in range(3):
                cls.pairs.append(("".join(rng.choices("ACGTN", k=n)),
                                  "".join(rng.choices("ACGTN", k=m))))
        cls.pairs += [("A" * 513, "A" * 513), ("A" * 257, "C" * 513),
                      ("NNNN", "NNNN"), ("TTACGTAAA", "GGACGTCCC"),
                      ("acgtn", "ACGTN"), ("A" * 300 + "C" * 20 + "G" * 300, "A" * 300 + "G" * 300)]
        cls.inp = cls.work / "pairs.txt"
        cls.inp.write_text("".join(f"p{i}\t{a}\t{b}\n" for i, (a, b) in enumerate(cls.pairs)), encoding="ascii")
        cls.expected = [reference(a, b) for a, b in cls.pairs]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def score(self, exe, *extra):
        out = self.work / "scores.txt"
        subprocess.run([str(exe), "--in", str(self.inp), "--out", str(out), "--repeat", "1", *extra],
                       check=True, capture_output=True, text=True)
        return [int(line.split("\t")[1]) for line in out.read_text().splitlines()]

    def test_cpu_against_independent_oracle(self):
        self.assertEqual(self.score(self.cpu), self.expected)

    def test_tile_boundaries_against_independent_oracle(self):
        self.assertEqual(self.score(self.tile), self.expected)

    def test_traceback_score_coordinates_and_consumed_bases(self):
        trace = self.work / "alignments.tsv"
        self.assertEqual(self.score(self.cpu, "--traceback", str(trace)), self.expected)
        with trace.open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(len(rows), len(self.pairs))
        for row, (a, b), expected in zip(rows, self.pairs, self.expected):
            x, y = row["aligned_a"], row["aligned_b"]
            self.assertEqual(len(x), len(y), row["pair_id"])
            self.assertEqual(x.replace("-", ""), a.upper()[int(row["a_start"]):int(row["a_end"])])
            self.assertEqual(y.replace("-", ""), b.upper()[int(row["b_start"]):int(row["b_end"])])
            self.assertFalse(any(c == d == "-" for c, d in zip(x, y)))
            score = sum(-2 if "-" in (c, d) else (2 if c == d else -1) for c, d in zip(x, y))
            self.assertEqual(score, expected, row["pair_id"])
            self.assertEqual(int(row["score"]), expected)

    def test_original_smoke_scores_unchanged(self):
        out = self.work / "smoke.txt"
        subprocess.run([str(self.cpu), "--in", str(ROOT / "data/smoke.txt"), "--out", str(out),
                        "--repeat", "1"], check=True, capture_output=True)
        self.assertEqual(out.read_bytes(), (ROOT / "data/smoke.golden.txt").read_bytes())

    def test_tiled_cuda_when_available(self):
        gpu = ROOT / "build/bin/sw_gpu.exe"
        if not gpu.is_file():
            gpu = ROOT / "build/bin/sw_gpu"
        if not gpu.is_file():
            self.skipTest("CUDA binary not found")
        # Includes non-square tiles, unequal lengths, and batches not divisible by four.
        self.assertEqual(self.score(gpu, "--version", "tiled"), self.expected)

    def test_streamed_cuda_multiple_chunks_when_available(self):
        gpu = ROOT / "build/bin/sw_gpu.exe"
        if not gpu.is_file():
            gpu = ROOT / "build/bin/sw_gpu"
        if not gpu.is_file():
            self.skipTest("CUDA binary not found")
        inp, out = self.work / "stream_pairs.txt", self.work / "stream_scores.txt"
        pairs = [("ACGT" * 8, "ACGT" * (7 + i % 3)) for i in range(2051)]
        inp.write_text("".join(f"p{i}\t{a}\t{b}\n" for i, (a, b) in enumerate(pairs)))
        subprocess.run([str(gpu), "--in", str(inp), "--out", str(out), "--repeat", "2",
                        "--version", "streamed"], capture_output=True, check=True)
        self.assertEqual([int(line.split("\t")[1]) for line in out.read_text().splitlines()],
                         [2 * min(len(a), len(b)) for a, b in pairs])


if __name__ == "__main__":
    unittest.main()
