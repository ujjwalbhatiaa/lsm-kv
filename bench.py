"""Micro-benchmark: python bench.py [n_keys]

Measures write throughput (with WAL fsync on every put), point-read
throughput after flush+compaction, range-scan speed, and bloom-filter
miss behaviour. Numbers are machine-dependent; they exist to show the
shape of the tradeoffs, not to compete with LevelDB.
"""

import random
import shutil
import sys
import tempfile
import time

from lsm_kv import LSMTree


def main(n: int = 20000) -> None:
    path = tempfile.mkdtemp(prefix="lsm-bench-")
    try:
        db = LSMTree(path, memtable_max_entries=2000, compaction_trigger=4)
        keys = [f"key-{i:06d}" for i in range(n)]
        value = b"x" * 100

        start = time.perf_counter()
        for key in keys:
            db.put(key, value)
        write_s = time.perf_counter() - start
        print(f"puts (WAL fsync each): {n:,} in {write_s:.2f}s = {n / write_s:,.0f} ops/sec")

        db.flush()
        db.compact()
        stats = db.stats()
        print(f"after flush+compact: {stats['sstable_count']} SSTable(s), "
              f"{stats['sstable_entries']:,} entries")

        rng = random.Random(1)
        probes = [rng.choice(keys) for _ in range(n)]
        start = time.perf_counter()
        hits = sum(1 for key in probes if db.get(key) is not None)
        read_s = time.perf_counter() - start
        print(f"point reads (hits={hits:,}): {n:,} in {read_s:.2f}s = {n / read_s:,.0f} ops/sec")

        misses = [f"missing-{i:06d}" for i in range(n)]
        start = time.perf_counter()
        found = sum(1 for key in misses if db.get(key) is not None)
        miss_s = time.perf_counter() - start
        print(f"point reads (misses, found={found}): {n:,} in {miss_s:.2f}s = {n / miss_s:,.0f} ops/sec")

        start = time.perf_counter()
        scanned = db.scan()
        scan_s = time.perf_counter() - start
        print(f"full range scan: {len(scanned):,} entries in {scan_s:.3f}s")
        db.close()
    finally:
        shutil.rmtree(path, ignore_errors=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20000)
