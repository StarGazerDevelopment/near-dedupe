"""CLI for near-dedupe (stdlib only)."""
from __future__ import annotations

import argparse
import json
import sys

from near_dedupe.minhash import (
    cluster_records,
    cross_check,
    dedupe_clusters,
    load_records,
)


def _common(p):
    p.add_argument("--text-field", default="text")
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--num-hashes", type=int, default=64)
    p.add_argument("--shingle", default="word", help="word | unigram | char3")
    p.add_argument("--json", action="store_true")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="near-dedupe",
        description="MinHash near-duplicate detection for text records.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Report near-duplicate clusters")
    p_scan.add_argument("input")
    _common(p_scan)

    p_dedupe = sub.add_parser("dedupe", help="Write records with near-duplicates removed")
    p_dedupe.add_argument("input")
    p_dedupe.add_argument("--out", required=True)
    _common(p_dedupe)

    p_cross = sub.add_parser("cross", help="Find near-duplicates across two files")
    p_cross.add_argument("a")
    p_cross.add_argument("b")
    _common(p_cross)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "scan":
            records = load_records(args.input, args.text_field)
            result = cluster_records(
                records,
                text_field=args.text_field,
                threshold=args.threshold,
                num_hashes=args.num_hashes,
                shingle_kind=args.shingle,
            )
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                print(
                    f"{len(result['clusters'])} near-duplicate cluster(s) among {len(records)} records "
                    f"(threshold {args.threshold})"
                )
                for cluster in result["clusters"]:
                    print(f"  cluster indices: {cluster}")
            return 0
        if args.command == "dedupe":
            records = load_records(args.input, args.text_field)
            result = cluster_records(
                records,
                text_field=args.text_field,
                threshold=args.threshold,
                num_hashes=args.num_hashes,
                shingle_kind=args.shingle,
            )
            kept, removed = dedupe_clusters(records, result["clusters"])
            with open(args.out, "w", encoding="utf-8") as fh:
                for r in kept:
                    fh.write((r if isinstance(r, str) else json.dumps(r)) + "\n")
            summary = {
                "input": args.input,
                "records_in": len(records),
                "records_out": len(kept),
                "removed": removed,
                "threshold": args.threshold,
                "clusters": len(result["clusters"]),
            }
            print(json.dumps(summary, indent=2) if args.json else
                  f"kept {len(kept)} of {len(records)} (removed {removed} near-duplicates) -> {args.out}")
            return 0
        if args.command == "cross":
            a = load_records(args.a, args.text_field)
            b = load_records(args.b, args.text_field)
            matches = cross_check(
                a, b,
                text_field=args.text_field,
                threshold=args.threshold,
                num_hashes=args.num_hashes,
                shingle_kind=args.shingle,
            )
            result = {
                "a": args.a,
                "b": args.b,
                "a_count": len(a),
                "b_count": len(b),
                "matches": matches,
                "match_count": len(matches),
            }
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                print(f"{len(matches)} cross-file match(es) at threshold {args.threshold}")
                for m in matches:
                    print(f"  {args.a}[{m['a']}] ~ {args.b}[{m['b']}]  jaccard~{m['jaccard']}")
            return 0
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
