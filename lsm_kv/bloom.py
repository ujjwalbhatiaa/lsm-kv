"""Bloom filter with double hashing (Kirsch-Mitzenmacher).

A Bloom filter answers set-membership queries in sub-linear space:
``might_contain`` returning False is a *guarantee* the key was never
added (zero false negatives); returning True means "probably present"
with a tunable false-positive rate. LSM trees keep one per SSTable so
point lookups can skip files that cannot contain the key without
touching disk.
"""

from __future__ import annotations

import hashlib
import math


class BloomFilter:
    """Probabilistic set membership with no false negatives."""

    def __init__(self, capacity: int = 1024, error_rate: float = 0.01) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if not 0.0 < error_rate < 1.0:
            raise ValueError("error_rate must be in (0, 1)")
        # Optimal bit-array size m and hash count k for (n, p):
        #   m = -n ln p / (ln 2)^2 ,  k = (m / n) ln 2
        self.capacity = capacity
        self.error_rate = error_rate
        self.num_bits = max(8, int(math.ceil(-capacity * math.log(error_rate) / (math.log(2) ** 2))))
        self.num_hashes = max(1, int(round((self.num_bits / capacity) * math.log(2))))
        self._bits = bytearray((self.num_bits + 7) // 8)
        self._count = 0

    # -- hashing ---------------------------------------------------------
    def _positions(self, key: str):
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        h1 = int.from_bytes(digest[:8], "big")
        h2 = int.from_bytes(digest[8:16], "big") or 1  # h2 must be non-zero
        for i in range(self.num_hashes):
            yield (h1 + i * h2) % self.num_bits

    # -- core API --------------------------------------------------------
    def add(self, key: str) -> None:
        for pos in self._positions(key):
            self._bits[pos >> 3] |= 1 << (pos & 7)
        self._count += 1

    def might_contain(self, key: str) -> bool:
        return all(self._bits[pos >> 3] & (1 << (pos & 7)) for pos in self._positions(key))

    __contains__ = might_contain

    def __len__(self) -> int:
        return self._count

    # -- serialization ---------------------------------------------------
    def to_bytes(self) -> bytes:
        header = f"{self.capacity},{self.error_rate},{self.num_bits},{self.num_hashes},{self._count}\n"
        return header.encode("ascii") + bytes(self._bits)

    @classmethod
    def from_bytes(cls, data: bytes) -> "BloomFilter":
        header, _, bits = data.partition(b"\n")
        capacity, error_rate, num_bits, num_hashes, count = header.decode("ascii").split(",")
        bf = cls.__new__(cls)
        bf.capacity = int(capacity)
        bf.error_rate = float(error_rate)
        bf.num_bits = int(num_bits)
        bf.num_hashes = int(num_hashes)
        bf._bits = bytearray(bits)
        bf._count = int(count)
        return bf
