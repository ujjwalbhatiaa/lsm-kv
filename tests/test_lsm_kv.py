"""Test suite for lsm-kv. Run: python -m unittest discover -s tests -v"""

import os
import random
import shutil
import tempfile
import unittest

from lsm_kv import BloomFilter, LSMTree
from lsm_kv import wal as wal_mod
from lsm_kv.sstable import SSTable, write_sstable


class LSMTestCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="lsm-test-")
        self.db_path = os.path.join(self.dir, "db")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def open(self, **kwargs):
        kwargs.setdefault("memtable_max_entries", 50)
        return LSMTree(self.db_path, **kwargs)


class TestBasicOperations(LSMTestCase):
    def test_put_get(self):
        with self.open() as db:
            db.put("a", "1")
            self.assertEqual(db.get("a"), b"1")

    def test_get_missing_returns_none(self):
        with self.open() as db:
            self.assertIsNone(db.get("nope"))

    def test_overwrite_newest_wins(self):
        with self.open() as db:
            db.put("k", "old")
            db.flush()
            db.put("k", "new")
            self.assertEqual(db.get("k"), b"new")

    def test_delete(self):
        with self.open() as db:
            db.put("k", "v")
            db.delete("k")
            self.assertIsNone(db.get("k"))

    def test_delete_survives_flush_and_reopen(self):
        with self.open() as db:
            db.put("k", "v")
            db.flush()
            db.delete("k")
            db.flush()
        with self.open() as db:
            self.assertIsNone(db.get("k"))

    def test_delete_missing_key(self):
        with self.open() as db:
            db.delete("ghost")
            self.assertIsNone(db.get("ghost"))

    def test_binary_values_round_trip(self):
        payload = bytes(range(256))
        with self.open() as db:
            db.put("bin", payload)
            db.flush()
            self.assertEqual(db.get("bin"), payload)

    def test_empty_value(self):
        with self.open() as db:
            db.put("empty", b"")
            self.assertEqual(db.get("empty"), b"")
            self.assertIn("empty", db)

    def test_contains(self):
        with self.open() as db:
            db.put("x", "1")
            self.assertIn("x", db)
            self.assertNotIn("y", db)

    def test_persistence_across_reopen(self):
        with self.open() as db:
            for i in range(200):
                db.put(f"key-{i:04d}", f"val-{i}")
        with self.open() as db:
            for i in range(200):
                self.assertEqual(db.get(f"key-{i:04d}"), f"val-{i}".encode())


class TestWALRecovery(LSMTestCase):
    def test_wal_replays_unflushed_writes(self):
        db = self.open()
        db.put("a", "1")
        db.put("b", "2")
        db.delete("a")
        db.close()  # no flush: data lives only in the WAL
        with self.open() as db2:
            self.assertIsNone(db2.get("a"))
            self.assertEqual(db2.get("b"), b"2")

    def test_torn_tail_is_discarded(self):
        db = self.open()
        db.put("good", "1")
        db.close()
        # Simulate a crash mid-append: garbage partial record at the tail.
        with open(os.path.join(self.db_path, "wal.log"), "ab") as fh:
            fh.write(b"\x00\x00\x10\x00partial-record-never-finished")
        with self.open() as db2:
            self.assertEqual(db2.get("good"), b"1")

    def test_corrupt_crc_stops_replay(self):
        path = os.path.join(self.dir, "wal.log")
        with wal_mod.WriteAheadLog(path) as log:
            log.append("put", "a", b"1")
            log.append("put", "b", b"2")
        with open(path, "r+b") as fh:  # flip a byte inside record 1's payload
            fh.seek(10)
            fh.write(b"X")
        records = list(wal_mod.replay(path))
        self.assertEqual(records, [])  # replay stops at first corrupt record

    def test_wal_truncated_after_flush(self):
        with self.open() as db:
            db.put("a", "1")
            db.flush()
            self.assertEqual(db.stats()["wal_bytes"], 0)


class TestFlushAndCompaction(LSMTestCase):
    def test_auto_flush_at_threshold(self):
        with self.open(memtable_max_entries=10) as db:
            for i in range(10):
                db.put(f"k{i}", "v")
            self.assertGreaterEqual(db.stats()["sstable_count"], 1)
            self.assertEqual(db.stats()["memtable_entries"], 0)

    def test_compaction_merges_and_dedupes(self):
        with self.open(compaction_trigger=100) as db:  # manual compaction only
            for round_no in range(3):
                for i in range(30):
                    db.put(f"key-{i:02d}", f"round-{round_no}")
                db.flush()
            self.assertEqual(db.stats()["sstable_count"], 3)
            db.compact()
            stats = db.stats()
            self.assertEqual(stats["sstable_count"], 1)
            self.assertEqual(stats["sstable_entries"], 30)  # old versions gone
            for i in range(30):
                self.assertEqual(db.get(f"key-{i:02d}"), b"round-2")

    def test_compaction_drops_tombstones(self):
        with self.open(compaction_trigger=100) as db:
            for i in range(20):
                db.put(f"k{i}", "v")
            db.flush()
            for i in range(20):
                db.delete(f"k{i}")
            db.flush()
            db.compact()
            self.assertEqual(db.stats()["sstable_entries"], 0)
            self.assertEqual(db.scan(), [])

    def test_auto_compaction_bounds_table_count(self):
        with self.open(memtable_max_entries=10, compaction_trigger=4) as db:
            for i in range(500):
                db.put(f"key-{i:04d}", "v" * 8)
            self.assertLessEqual(db.stats()["sstable_count"], 4)
            for i in range(500):
                self.assertEqual(db.get(f"key-{i:04d}"), b"v" * 8)

    def test_compaction_correctness_random_workload(self):
        rng = random.Random(42)
        model = {}
        with self.open(memtable_max_entries=25, compaction_trigger=3) as db:
            for step in range(2000):
                key = f"k{rng.randrange(200):03d}"
                if rng.random() < 0.3:
                    db.delete(key)
                    model.pop(key, None)
                else:
                    value = f"v{step}".encode()
                    db.put(key, value)
                    model[key] = value
            self.assertEqual(dict(db.scan()), model)
            for key, value in model.items():
                self.assertEqual(db.get(key), value)


class TestRangeScan(LSMTestCase):
    def test_scan_ordering_across_tables(self):
        with self.open(memtable_max_entries=10, compaction_trigger=100) as db:
            keys = [f"key-{i:03d}" for i in range(100)]
            random.Random(7).shuffle(keys)
            for key in keys:
                db.put(key, key.upper())
            result = db.scan()
            self.assertEqual([k for k, _ in result], sorted(keys))

    def test_scan_bounds(self):
        with self.open() as db:
            for i in range(10):
                db.put(f"k{i}", str(i))
            self.assertEqual([k for k, _ in db.scan("k3", "k7")], ["k3", "k4", "k5", "k6"])
            self.assertEqual([k for k, _ in db.scan(end="k2")], ["k0", "k1"])
            self.assertEqual([k for k, _ in db.scan(start="k8")], ["k8", "k9"])

    def test_scan_skips_tombstones_and_shadowed(self):
        with self.open(compaction_trigger=100) as db:
            db.put("a", "1")
            db.put("b", "1")
            db.flush()
            db.put("a", "2")
            db.delete("b")
            db.put("c", "1")
            self.assertEqual(db.scan(), [("a", b"2"), ("c", b"1")])


class TestBloomFilter(unittest.TestCase):
    def test_no_false_negatives(self):
        bf = BloomFilter(capacity=1000, error_rate=0.01)
        keys = [f"user:{i}" for i in range(1000)]
        for key in keys:
            bf.add(key)
        for key in keys:  # the hard guarantee: never a false negative
            self.assertTrue(bf.might_contain(key), key)

    def test_false_positive_rate_near_target(self):
        bf = BloomFilter(capacity=1000, error_rate=0.01)
        for i in range(1000):
            bf.add(f"in:{i}")
        false_positives = sum(1 for i in range(10000) if bf.might_contain(f"out:{i}"))
        # Target 1% => expect ~100/10000; allow generous statistical slack.
        self.assertLess(false_positives / 10000, 0.03)

    def test_serialization_round_trip(self):
        bf = BloomFilter(capacity=100, error_rate=0.01)
        for i in range(100):
            bf.add(f"k{i}")
        restored = BloomFilter.from_bytes(bf.to_bytes())
        for i in range(100):
            self.assertTrue(restored.might_contain(f"k{i}"))
        self.assertEqual(len(restored), 100)


class TestSSTable(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="sst-test-")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_point_lookups_and_tombstone(self):
        path = os.path.join(self.dir, "t.sst")
        entries = [(f"k{i:03d}", f"v{i}".encode()) for i in range(100)]
        entries.append(("k999", None))  # tombstone sorts last
        write_sstable(path, entries)
        with SSTable(path) as table:
            self.assertEqual(table.count, 101)
            self.assertEqual(table.get("k042"), (True, b"v42"))
            self.assertEqual(table.get("k999"), (True, None))
            found, _ = table.get("absent")
            self.assertFalse(found)

    def test_scan_uses_index(self):
        path = os.path.join(self.dir, "t.sst")
        write_sstable(path, [(f"k{i:03d}", b"v") for i in range(100)])
        with SSTable(path) as table:
            got = [k for k, _ in table.scan("k050", "k055")]
            self.assertEqual(got, [f"k{i:03d}" for i in range(50, 55)])


class TestCLI(LSMTestCase):
    def test_cli_round_trip(self):
        from lsm_kv.cli import main

        self.assertEqual(main(["--db", self.db_path, "put", "name", "ujjwal"]), 0)
        self.assertEqual(main(["--db", self.db_path, "get", "name"]), 0)
        self.assertEqual(main(["--db", self.db_path, "get", "missing"]), 1)
        self.assertEqual(main(["--db", self.db_path, "scan"]), 0)
        self.assertEqual(main(["--db", self.db_path, "stats"]), 0)
        self.assertEqual(main(["--db", self.db_path, "delete", "name"]), 0)
        self.assertEqual(main(["--db", self.db_path, "get", "name"]), 1)


if __name__ == "__main__":
    unittest.main()
