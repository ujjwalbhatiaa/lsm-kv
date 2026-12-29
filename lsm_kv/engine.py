"""LSM-tree storage engine.

Write path:  WAL append (fsync) -> sorted memtable -> (when full)
flush to an immutable SSTable -> WAL truncated.

Read path:   memtable first, then SSTables newest-to-oldest. Each
SSTable consults its bloom filter before touching disk, so most
misses cost one in-memory check per file.

Compaction is size-tiered: once ``compaction_trigger`` SSTables have
accumulated they are merge-sorted into a single table (newest version
of each key wins, tombstones are dropped because the merge covers
every table). This bounds read amplification to a small constant
number of files while keeping write amplification low.
"""

from __future__ import annotations

import bisect
import heapq
import os
import re
import threading
from typing import Dict, Iterator, List, Optional, Tuple

from . import wal as wal_mod
from .sstable import SSTable, write_sstable

_TABLE_RE = re.compile(r"^sst-(\d+)\.sst$")


class MemTable:
    """Sorted in-memory table: dict for O(1) lookup + sorted key list."""

    def __init__(self) -> None:
        self._data: Dict[str, Optional[bytes]] = {}
        self._keys: List[str] = []  # kept sorted via bisect.insort
        self.approx_bytes = 0

    def put(self, key: str, value: Optional[bytes]) -> None:
        if key not in self._data:
            bisect.insort(self._keys, key)
            self.approx_bytes += len(key)
        old = self._data.get(key)
        if old:
            self.approx_bytes -= len(old)
        if value:
            self.approx_bytes += len(value)
        self._data[key] = value

    def get(self, key: str) -> Tuple[bool, Optional[bytes]]:
        if key in self._data:
            return True, self._data[key]
        return False, None

    def items(self) -> Iterator[Tuple[str, Optional[bytes]]]:
        for key in self._keys:
            yield key, self._data[key]

    def scan(self, start: Optional[str], end: Optional[str]) -> Iterator[Tuple[str, Optional[bytes]]]:
        lo = 0 if start is None else bisect.bisect_left(self._keys, start)
        hi = len(self._keys) if end is None else bisect.bisect_left(self._keys, end)
        for key in self._keys[lo:hi]:
            yield key, self._data[key]

    def __len__(self) -> int:
        return len(self._data)


class LSMTree:
    """A log-structured merge-tree key-value store.

    Keys are strings; values are bytes (``str`` values are UTF-8
    encoded on write and returned as bytes on read).

    >>> db = LSMTree("/tmp/demo-db")          # doctest: +SKIP
    >>> db.put("hello", "world")              # doctest: +SKIP
    >>> db.get("hello")                       # doctest: +SKIP
    b'world'
    """

    def __init__(
        self,
        directory: str,
        memtable_max_entries: int = 1000,
        compaction_trigger: int = 4,
        fsync: bool = True,
    ) -> None:
        self.directory = directory
        self.memtable_max_entries = memtable_max_entries
        self.compaction_trigger = compaction_trigger
        self.fsync = fsync
        self._lock = threading.RLock()
        os.makedirs(directory, exist_ok=True)

        self._tables: List[Tuple[int, SSTable]] = []  # (seq, table), newest first
        self._next_seq = 1
        for name in os.listdir(directory):
            match = _TABLE_RE.match(name)
            if match:
                seq = int(match.group(1))
                self._tables.append((seq, SSTable(os.path.join(directory, name))))
                self._next_seq = max(self._next_seq, seq + 1)
            elif name.endswith(".tmp"):
                # Leftover from a crash mid-flush/compaction: never visible.
                try:
                    os.remove(os.path.join(directory, name))
                except OSError:
                    pass
        self._tables.sort(key=lambda pair: pair[0], reverse=True)

        # Crash recovery: replay the WAL into a fresh memtable.
        self._memtable = MemTable()
        self._wal_path = os.path.join(directory, "wal.log")
        for op, key, value in wal_mod.replay(self._wal_path):
            self._memtable.put(key, value if op == "put" else None)
        self._wal = wal_mod.WriteAheadLog(self._wal_path, fsync=fsync)
        self._closed = False

    # -- writes ----------------------------------------------------------
    def put(self, key: str, value) -> None:
        if isinstance(value, str):
            value = value.encode("utf-8")
        if not isinstance(value, (bytes, bytearray)):
            raise TypeError("value must be bytes or str")
        with self._lock:
            self._check_open()
            self._wal.append("put", key, bytes(value))
            self._memtable.put(key, bytes(value))
            self._maybe_flush()

    def delete(self, key: str) -> None:
        """Write a tombstone. Deleting a missing key is a no-op read-wise."""
        with self._lock:
            self._check_open()
            self._wal.append("delete", key, None)
            self._memtable.put(key, None)
            self._maybe_flush()

    # -- reads -----------------------------------------------------------
    def get(self, key: str) -> Optional[bytes]:
        """Return the value for ``key``, or None if absent/deleted."""
        with self._lock:
            self._check_open()
            found, value = self._memtable.get(key)
            if found:
                return value
            for _seq, table in self._tables:  # newest first
                found, value = table.get(key)
                if found:
                    return value  # may be a tombstone (None)
            return None

    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None

    def scan(
        self, start: Optional[str] = None, end: Optional[str] = None
    ) -> List[Tuple[str, bytes]]:
        """Range scan: live (key, value) pairs with start <= key < end, sorted."""
        with self._lock:
            self._check_open()
            # Merge sources newest-first; first writer of a key wins.
            sources = [self._memtable.scan(start, end)]
            sources += [table.scan(start, end) for _seq, table in self._tables]
            merged: Dict[str, Optional[bytes]] = {}
            for source in sources:
                for key, value in source:
                    if key not in merged:
                        merged[key] = value
            return sorted((k, v) for k, v in merged.items() if v is not None)

    # -- maintenance -----------------------------------------------------
    def flush(self) -> None:
        """Force the memtable out to a new SSTable (no-op if empty)."""
        with self._lock:
            self._check_open()
            if len(self._memtable) == 0:
                return
            seq = self._next_seq
            self._next_seq += 1
            path = os.path.join(self.directory, f"sst-{seq:06d}.sst")
            write_sstable(path, self._memtable.items())
            self._tables.insert(0, (seq, SSTable(path)))
            self._memtable = MemTable()
            self._wal.truncate()
            if len(self._tables) >= self.compaction_trigger:
                self.compact()

    def compact(self) -> None:
        """Size-tiered compaction: merge all SSTables into one.

        Newest version of each key wins; tombstones are dropped since
        the merge covers every table (nothing older can resurface).
        """
        with self._lock:
            self._check_open()
            if len(self._tables) < 2:
                return
            # heapq.merge over per-table iterators tagged with recency.
            tagged = []
            for rank, (_seq, table) in enumerate(self._tables):
                tagged.append(((key, rank, value) for key, value in table))
            merged_entries: List[Tuple[str, Optional[bytes]]] = []
            current_key: Optional[str] = None
            for key, _rank, value in heapq.merge(*tagged, key=lambda e: (e[0], e[1])):
                if key == current_key:
                    continue  # older version of a key we already kept
                current_key = key
                if value is not None:  # drop tombstones
                    merged_entries.append((key, value))

            seq = self._next_seq
            self._next_seq += 1
            path = os.path.join(self.directory, f"sst-{seq:06d}.sst")
            write_sstable(path, merged_entries)
            old_tables = self._tables
            self._tables = [(seq, SSTable(path))]
            for _seq, table in old_tables:
                table.close()
                os.remove(table.path)

    def stats(self) -> dict:
        with self._lock:
            return {
                "directory": self.directory,
                "memtable_entries": len(self._memtable),
                "memtable_bytes": self._memtable.approx_bytes,
                "sstable_count": len(self._tables),
                "sstable_entries": sum(t.count for _s, t in self._tables),
                "sstable_files": [os.path.basename(t.path) for _s, t in self._tables],
                "wal_bytes": os.path.getsize(self._wal_path) if os.path.exists(self._wal_path) else 0,
            }

    # -- lifecycle -------------------------------------------------------
    def _maybe_flush(self) -> None:
        if len(self._memtable) >= self.memtable_max_entries:
            self.flush()

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError("LSMTree is closed")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._wal.close()
            for _seq, table in self._tables:
                table.close()

    def __enter__(self) -> "LSMTree":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
