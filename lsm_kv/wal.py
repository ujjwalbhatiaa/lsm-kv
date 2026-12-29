"""Write-ahead log (WAL) with CRC-framed records and crash recovery.

Every mutation is appended to the WAL *before* it is applied to the
memtable, and fsynced, so an acknowledged write survives a process
crash. Each record is framed as::

    +----------------+------------------+----------------------+
    | payload len 4B | payload CRC32 4B | JSON payload (UTF-8) |
    +----------------+------------------+----------------------+

On recovery the log is replayed front to back. The first record that
is truncated or fails its CRC check marks the crash point: replay
stops there and the torn tail is discarded, which is exactly the
behaviour you want after a crash mid-append.
"""

from __future__ import annotations

import base64
import json
import os
import struct
import zlib
from typing import Iterator, Optional, Tuple

_HEADER = struct.Struct(">II")  # payload length, payload crc32
MAX_PAYLOAD = 64 * 1024 * 1024  # sanity bound against corrupt lengths

# A replayed record: (op, key, value-or-None). op is "put" or "delete".
Record = Tuple[str, str, Optional[bytes]]


def encode_record(op: str, key: str, value: Optional[bytes]) -> bytes:
    payload = json.dumps(
        {
            "op": op,
            "k": key,
            "v": None if value is None else base64.b64encode(value).decode("ascii"),
        },
        separators=(",", ":"),
    ).encode("utf-8")
    return _HEADER.pack(len(payload), zlib.crc32(payload) & 0xFFFFFFFF) + payload


class WriteAheadLog:
    """Append-only log; one instance owns one file."""

    def __init__(self, path: str, fsync: bool = True) -> None:
        self.path = path
        self.fsync = fsync
        self._fh = open(path, "ab")

    def append(self, op: str, key: str, value: Optional[bytes]) -> None:
        self._fh.write(encode_record(op, key, value))
        self._fh.flush()
        if self.fsync:
            os.fsync(self._fh.fileno())

    def truncate(self) -> None:
        """Reset the log to empty (called after a memtable flush)."""
        self._fh.close()
        with open(self.path, "wb") as fh:
            fh.flush()
            if self.fsync:
                os.fsync(fh.fileno())
        self._fh = open(self.path, "ab")

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()

    def __enter__(self) -> "WriteAheadLog":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def replay(path: str) -> Iterator[Record]:
    """Yield intact records from ``path``, stopping at the first torn one."""
    if not os.path.exists(path):
        return
    with open(path, "rb") as fh:
        data = fh.read()
    offset = 0
    while offset + _HEADER.size <= len(data):
        length, crc = _HEADER.unpack_from(data, offset)
        if length > MAX_PAYLOAD:
            break  # corrupt length: treat as crash point
        start = offset + _HEADER.size
        end = start + length
        if end > len(data):
            break  # truncated payload: crash mid-append
        payload = data[start:end]
        if zlib.crc32(payload) & 0xFFFFFFFF != crc:
            break  # torn / corrupted record
        try:
            obj = json.loads(payload.decode("utf-8"))
            value = None if obj["v"] is None else base64.b64decode(obj["v"])
            yield obj["op"], obj["k"], value
        except (ValueError, KeyError, TypeError):
            break
        offset = end
