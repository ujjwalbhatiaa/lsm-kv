# lsm-kv — a log-structured merge-tree key-value store from scratch

A persistent key-value store built on the same architecture as LevelDB,
RocksDB, and Cassandra's storage engine: writes go to a write-ahead log
and a sorted in-memory table, flush to immutable sorted files (SSTables)
on disk, and are merged back together by compaction. Pure Python 3,
standard library only — no dependencies.

## Architecture

```
                put / delete
                     |
                     v
          +---------------------+      fsync on every write
          |   Write-ahead log   |----> wal.log (CRC-framed records)
          +---------------------+
                     |
                     v
          +---------------------+      sorted keys, O(1) point lookup
          |      Memtable       |
          +---------------------+
                     |  flush when full (atomic rename into place)
                     v
   +----------+  +----------+  +----------+      immutable, sorted
   | SSTable  |  | SSTable  |  | SSTable  |      sparse index + bloom
   | (newest) |  |          |  | (oldest) |      filter per file
   +----------+  +----------+  +----------+
                     |
                     |  size-tiered compaction: merge-sort all tables,
                     v  newest version wins, tombstones dropped
               +-----------+
               |  SSTable  |
               +-----------+

   get(key):  memtable -> SSTables newest-to-oldest,
              bloom filter checked before any disk read
   scan(a,b): merge of memtable + all SSTables, newest wins,
              tombstones hidden, output sorted
```

### Components

- **Write-ahead log** (`lsm_kv/wal.py`) — every mutation is appended
  and fsynced *before* it touches the memtable, so an acknowledged
  write survives a crash. Records are length-prefixed and CRC32-checked;
  recovery replays the log and stops at the first torn/corrupt record,
  discarding exactly the partial write a crash left behind.
- **Memtable** (`lsm_kv/engine.py`) — sorted in-memory table (dict +
  bisect-maintained key list). Flushed to an SSTable at a configurable
  size threshold, after which the WAL is truncated.
- **SSTables** (`lsm_kv/sstable.py`) — immutable sorted files with a
  binary record format, a **sparse index** (every 16th key + offset, so
  a point lookup scans at most 16 records), and a **bloom filter** in a
  fixed-size footer. Written to a temp file and atomically renamed, so
  a crash mid-flush never exposes a half-written table.
- **Bloom filters** (`lsm_kv/bloom.py`) — sized from the standard
  optimal formulas for a 1% false-positive target, using
  Kirsch–Mitzenmacher double hashing from a single SHA-256. Zero false
  negatives: a "not present" answer is a guarantee, which is what makes
  skipping files safe.
- **Compaction** — size-tiered: once N SSTables accumulate (default 4)
  they are merge-sorted into one. The newest version of each key wins;
  tombstones are dropped because the merge covers every table, so no
  older value can resurface. This bounds read amplification to a small
  constant number of files.
- **Tombstones** — deletes are writes, not erasures: a tombstone in a
  newer table shadows values in older tables until compaction reclaims
  both.

## Usage

### Library

```python
from lsm_kv import LSMTree

with LSMTree("my-db") as db:
    db.put("user:1", "Ada")
    db.put("user:2", "Grace")
    db.get("user:1")            # b"Ada"
    db.scan("user:", "user;")   # [("user:1", b"Ada"), ("user:2", b"Grace")]
    db.delete("user:1")
    db.get("user:1")            # None
    db.stats()                  # memtable / SSTable / WAL sizes
```

Keys are strings; values are bytes (strings are UTF-8 encoded on write).
Options: `memtable_max_entries`, `compaction_trigger`, `fsync`.

### CLI

```console
$ python -m lsm_kv --db my-db put hello world
OK
$ python -m lsm_kv --db my-db get hello
world
$ python -m lsm_kv --db my-db scan
hello	world
$ python -m lsm_kv --db my-db stats
{
  "directory": "my-db",
  "memtable_entries": 1,
  ...
}
$ python -m lsm_kv --db my-db compact
OK
```

## Benchmarks

Measured with `python bench.py 20000` (20,000 keys, 100-byte values,
WAL fsync on **every** put):

```
puts (WAL fsync each): 20,000 in 0.61s = 32,731 ops/sec
after flush+compact: 1 SSTable(s), 20,000 entries
point reads (hits=20,000): 20,000 in 0.47s = 42,292 ops/sec
point reads (misses, found=0): 20,000 in 0.07s = 294,301 ops/sec
full range scan: 20,000 entries in 0.043s
```

The miss path is ~7x faster than the hit path because the bloom filter
answers "definitely not here" in memory, with no disk read at all —
that asymmetry is the whole point of putting a bloom filter on every
SSTable. Numbers are machine-dependent; run `bench.py` to reproduce.

## Design decisions & tradeoffs

- **Why LSM over a B-tree?** Writes are always sequential appends (WAL,
  then whole-file flushes), which is why LSM stores dominate
  write-heavy workloads. The cost is read amplification (checking
  several files) and compaction write amplification — both bounded here
  by bloom filters and the tier trigger.
- **fsync per write** is the durability/throughput knob: it makes every
  acknowledged `put` crash-safe at some throughput cost. `fsync=False`
  trades that guarantee for speed (group-commit style batching would be
  the production middle ground).
- **Merge-all compaction** (rather than leveled) keeps the engine
  simple and makes tombstone-dropping trivially correct; the tradeoff
  is rewriting the whole dataset per compaction. Leveled compaction
  would cut write amplification for large datasets.
- **Sparse index in memory** trades a small amount of RAM (1 key per 16
  records) for at most one small block scan per point lookup.
- Single-process, single-writer; a lock makes the API thread-safe
  within one process. No multi-key transactions — each `put`/`delete`
  is atomic and durable on its own.

## Tests

28 tests covering put/get/delete, overwrite ordering across tables,
WAL replay, torn-tail and CRC-corruption recovery, flush thresholds,
compaction correctness (including a 2,000-step randomized workload
checked against a dict model), tombstone reclamation, range-scan
ordering/bounds, bloom-filter false-negative-freedom and
false-positive rate, SSTable point lookups, and the CLI:

```console
$ python -m unittest discover -s tests -v
Ran 28 tests in 0.257s
OK
```

## License

MIT — see [LICENSE](LICENSE).
