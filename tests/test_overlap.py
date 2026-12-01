from pathlib import Path
from contextlib import closing
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_overlap import inspect, intersection_ns


class OverlapTests(unittest.TestCase):
    def test_overlapping_kernels_are_not_transfer_overlap(self):
        self.assertEqual(intersection_ns([(10, 50), (20, 60)], [(0, 10), (60, 70)]), 0)

    def test_overlap_is_union_not_double_counted(self):
        self.assertEqual(intersection_ns([(10, 50), (20, 60)], [(0, 30), (20, 70)]), 50)

    def test_sqlite_selection_and_memcpy_directions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.sqlite"
            with closing(sqlite3.connect(path)) as connection:
                connection.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER,end INTEGER)")
                connection.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER,end INTEGER,copyKind INTEGER)")
                connection.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?)", [(1, 5), (10, 50), (20, 60)])
                connection.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?)", [(0, 15, 1), (55, 70, 2), (0, 100, 3)])
                connection.commit()
            report = inspect(path, 2)
            self.assertEqual(report["max_concurrent_kernels"], 2)
            self.assertAlmostEqual(report["copy_compute_overlap_ms"], 10 / 1e6)


if __name__ == "__main__":
    unittest.main()
