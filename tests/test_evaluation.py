import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.public_dna import load_public, prepare_grid, read_genome, sha256

spec = importlib.util.spec_from_file_location("full_scope", ROOT / "bench/full_scope.py")
scope = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scope)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="sw_data_tests_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.public = self.root / "public"
        self.public.mkdir()
        self.sequences = ["ACGT" * 40, "ACGA" * 40]
        sources = json.loads((ROOT / "data/public_sources.json").read_text())
        for source, seq in zip(sources, self.sequences):
            fasta = self.public / (source["accession"] + ".fasta")
            fasta.write_text(f">{source['accession']} synthetic UNIT TEST fixture\n{seq}\n", encoding="ascii")
            fasta.with_suffix(".json").write_text(json.dumps({"sha256": sha256(fasta)}))

    def prepare(self, folder):
        with contextlib.redirect_stdout(io.StringIO()):
            return prepare_grid(folder, [17, 31], [1, 3], ["synthetic", "public"], self.public)

    def test_preparation_is_reproducible_and_records_public_windows(self):
        a = self.prepare(self.root / "a")
        b = self.prepare(self.root / "b")
        self.assertEqual([c["sha256"] for c in a["cases"]], [c["sha256"] for c in b["cases"]])
        for case in a["cases"]:
            lines = [s.split("\t") for s in Path(case["input"]).read_text().splitlines() if not s.startswith("#")]
            self.assertEqual(len(lines), case["n_pairs"])
            self.assertEqual(sum(len(x) * len(y) for _, x, y in lines), case["cells"])
            if case["dataset"] == "public":
                for (_, x, y), w in zip(lines, case["windows"]):
                    self.assertEqual(x, self.sequences[0][w["a_start"]:w["a_end"]])
                    self.assertEqual(y, self.sequences[1][w["b_start"]:w["b_end"]])

    def test_source_hash_mismatch_is_rejected(self):
        fasta = self.public / "NC_000913.3.fasta"
        fasta.write_text(fasta.read_text().replace("ACGT", "AAAA"))
        with self.assertRaisesRegex(ValueError, "hash differs"):
            load_public(self.public)

    def test_missing_sources_require_explicit_download(self):
        with self.assertRaisesRegex(ValueError, "--download"):
            load_public(self.root / "missing")

    def test_invalid_fasta_is_rejected(self):
        fasta = self.root / "invalid.fasta"
        for text in [">\nACGT", ">WRONG\nACGT", ">NC_000913.3\nACGT\n>OTHER\nACGT", "ACGT", ">NC_000913.3\nACX"]:
            fasta.write_text(text)
            with self.assertRaises(ValueError):
                read_genome(fasta, "NC_000913.3")

    def test_missing_timings_and_wrong_repeat_indices_are_rejected(self):
        with self.assertRaises(ValueError):
            scope.timings("tiled,1,1000,0,1,2\n", "tiled", 1, 2)
        with self.assertRaises(ValueError):
            scope.timings("tiled,1,1000,0,1,2\ntiled,1,1000,0,1,2\n", "tiled", 1, 2)
        with self.assertRaises(ValueError):
            scope.timings("v3,1,1000,0,1,2\n", "tiled", 1, 1)
        with self.assertRaises(ValueError):
            scope.timings("tiled,1,1000,0,nan,2\n", "tiled", 1, 1)

    def test_incorrect_gpu_scores_stop_evaluation(self):
        def fake_run(command):
            out = Path(command[command.index("--out") + 1])
            cpu = command[0] == "cpu"
            out.write_text("p0\t20\n" if cpu else "p0\t19\n")
            return SimpleNamespace(stderr=("cpu" if cpu else "tiled") + ",1,1000,0,1,2\n")
        case = {"id": "fixture", "cells": 1_000_000, "input": "unused", "n_pairs": 1}
        with patch.object(scope, "run", side_effect=fake_run), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "do not match CPU"):
                scope.measure_case(case, "cpu", "gpu", ["tiled"], 1, 1, self.root / "work")

    def test_aggregation_keeps_datasets_separate_and_uses_actual_cells(self):
        completed = []
        for dataset, cells in [("synthetic", 2_000_000), ("public", 3_000_000)]:
            completed.append({"case": {"dataset": dataset, "n_pairs": 1, "seq_len": 1000, "cells": cells, "seed": 4},
                              "measurements": {"cpu": [{"repeat_idx": 0, "kernel_ms": 10., "total_ms": 10.}],
                                               "tiled": [{"repeat_idx": 0, "kernel_ms": 1., "total_ms": 2.}]}})
        scope.write_tables(self.root, completed, "Test GPU")
        import csv
        with (self.root / "bench_summary_public.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual({r["dataset"] for r in rows}, {"public"})
        tiled = next(r for r in rows if r["version"] == "tiled")
        self.assertEqual(float(tiled["gcups_total"]), 1.5)
        self.assertEqual(float(tiled["speedup_total_vs_cpu"]), 5.)


if __name__ == "__main__":
    unittest.main()
