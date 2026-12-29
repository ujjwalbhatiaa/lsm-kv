"""SSTable: an immutable, sorted on-disk table.

File layout::

    +------------------------------+  <- data section: sorted records
    | record | record | ...        |     record = keylen u32 | vallen i32
    +------------------------------+             | key bytes | value bytes
    | sparse index (JSON)          |     vallen = -1  =>  tombstone
    +------------------------------+
    | bloom filter                 |
    +------------------------------+
    | footer (fixed 40 bytes)      |  index_off, index_len, bloom_off,
    +------------------------------+  bloom_len, count, magic

The sparse index stores the key and file offset of every
``INDEX_INTERVAL``-th record, so a point lookup binary-searches the
index in memory, seeks to one block, and scans at most
``INDEX_INTERVAL`` records. The bloom filter lets lookups skip the
file entirely when the key is definitely absent.
"""

from __future__ import annotations

import bisect
import json
import os
import struct
from typing import Iterable, Iterator, List, Optional, Tuple

from .bloom import BloomFilter

INDEX_INTERVAL = 16
_MAGIC = b"LSMKV001"
_FOOTER = struct.Struct(">QQQQI8s")  # index_off, index_len, bloom_off, bloom_len, count, magic
_RECORD = struct.Struct(">Ii")  # key length, value length (-1 = tombstone)

Entry = Tuple[str, Optional[bytes]]  # (key, value); None value = tombstone


def write_sstable(path: str, entries: Iterable[Entry]) -> int:
    """Write ``entries`` (must be sorted by key, unique) to ``path``.

    Writes to a temp file and atomically renames, so a crash during a
    flush/compaction never leaves a half-written table visible.
    Returns the number of entries written.
    """
    tmp_path = path + ".tmp"
    index: List[Tuple[str, int]] = []
    keys: List[str] = []
    count = 0
    with open(tmp_path, "wb") as fh:
        for key, value in entries:
            if count % INDEX_INTERVAL == 0:
                index.append((key, fh.tell()))
            keys.append(key)
            key_bytes = key.encode("utf-8")
            if value is None:
                fh.write(_RECORD.pack(len(key_bytes), -1))
                fh.write(key_bytes)
            else:
                fh.write(_RECORD.pack(len(key_bytes), len(value)))
                fh.write(key_bytes)
                fh.write(value)
            count += 1

        bloom = BloomFilter(capacity=max(count, 16), error_rate=0.01)
        for key in keys:
            bloom.add(key)

        index_off = fh.tell()
        index_bytes = json.dumps(index, separators=(",", ":")).encode("utf-8")
        fh.write(index_bytes)
        bloom_off = fh.tell()
        bloom_bytes = bloom.to_bytes()
        fh.write(bloom_bytes)
        fh.write(_FOOTER.pack(index_off, len(index_bytes), bloom_off, len(bloom_bytes), count, _MAGIC))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)
    return count


class SSTable:
    """Read handle over one SSTable file. Index + bloom live in memory."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._fh = open(path, "rb")
        self._fh.seek(0, os.SEEK_END)
        size = self._fh.tell()
        if size < _FOOTER.size:
            raise ValueError(f"{path}: too small to be an SSTable")
        self._fh.seek(size - _FOOTER.size)
        index_off, index_len, bloom_off, bloom_len, count, magic = _FOOTER.unpack(
            self._fh.read(_FOOTER.size)
        )
        if magic != _MAGIC:
            raise ValueError(f"{path}: bad SSTable magic")
        self.count = count
        self._data_end = index_off
        self._fh.seek(index_off)
        raw_index = json.loads(self._fh.read(index_len).decode("utf-8"))
        self._index: List[Tuple[str, int]] = [(k, int(o)) for k, o in raw_index]
        self._index_keys = [k for k, _ in self._index]
        self._fh.seek(bloom_off)
        self.bloom = BloomFilter.from_bytes(self._fh.read(bloom_len))

    # -- reads -----------------------------------------------------------
    def get(self, key: str) -> Tuple[bool, Optional[bytes]]:
        """Return (found, value). found=True with value=None is a tombstone."""
        if not self.bloom.might_contain(key):
            return False, None
        # Last index entry with index_key <= key gives the block to scan.
        pos = bisect.bisect_right(self._index_keys, key) - 1
        if pos < 0:
            return False, None
        offset = self._index[pos][1]
        for found_key, value in self._iter_from(offset):
            if found_key == key:
                return True, value
            if found_key > key:
                break
        return False, None

    def _iter_from(self, offset: int) -> Iterator[Entry]:
        self._fh.seek(offset)
        while self._fh.tell() < self._data_end:
            header = self._fh.read(_RECORD.size)
            if len(header) < _RECORD.size:
                break
            key_len, val_len = _RECORD.unpack(header)
            key = self._fh.read(key_len).decode("utf-8")
            value = None if val_len < 0 else self._fh.read(val_len)
            yield key, value

    def __iter__(self) -> Iterator[Entry]:
        return self._iter_from(0)

    def scan(self, start: Optional[str], end: Optional[str]) -> Iterator[Entry]:
        """Yield entries with start <= key < end (None = unbounded)."""
        if start is None:
            offset = 0
        else:
            pos = bisect.bisect_right(self._index_keys, start) - 1
            offset = self._index[pos][1] if pos >= 0 else 0
        for key, value in self._iter_from(offset):
            if end is not None and key >= end:
                break
            if start is None or key >= start:
                yield key, value

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "SSTable":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
