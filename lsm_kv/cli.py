"""Command-line interface: ``python -m lsm_kv --db DIR <command>``."""

from __future__ import annotations

import argparse
import json
import sys

from .engine import LSMTree


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lsm-kv", description="Log-structured merge-tree key-value store")
    parser.add_argument("--db", default="lsm-db", help="database directory (default: lsm-db)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("put", help="store a key/value pair")
    p.add_argument("key")
    p.add_argument("value")

    p = sub.add_parser("get", help="print the value for a key")
    p.add_argument("key")

    p = sub.add_parser("delete", help="delete a key (writes a tombstone)")
    p.add_argument("key")

    p = sub.add_parser("scan", help="range scan, start inclusive / end exclusive")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)

    sub.add_parser("compact", help="merge all SSTables into one")
    sub.add_parser("flush", help="flush the memtable to an SSTable")
    sub.add_parser("stats", help="print engine statistics as JSON")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    with LSMTree(args.db) as db:
        if args.command == "put":
            db.put(args.key, args.value)
            print("OK")
        elif args.command == "get":
            value = db.get(args.key)
            if value is None:
                print("(nil)")
                return 1
            print(value.decode("utf-8", errors="replace"))
        elif args.command == "delete":
            db.delete(args.key)
            print("OK")
        elif args.command == "scan":
            for key, value in db.scan(args.start, args.end):
                print(f"{key}\t{value.decode('utf-8', errors='replace')}")
        elif args.command == "compact":
            db.compact()
            print("OK")
        elif args.command == "flush":
            db.flush()
            print("OK")
        elif args.command == "stats":
            print(json.dumps(db.stats(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
