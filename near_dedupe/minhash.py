"""MinHash over word/char shingles and Jaccard estimation (stdlib only)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
MERSENNE = (1 << 61) - 1


def _stable_hash64(text):
    return struct.unpack("<Q", hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest())[0]


def shingles(text, kind="word"):
    """Return the set of shingles for a text."""
    text = text or ""
    if kind == "word":
        words = _TOKEN_RE.findall(text.lower())
        if len(words) < 2:
            return set(words)
        return set(zip(words, words[1:]))
    if kind == "unigram":
        return set(_TOKEN_RE.findall(text.lower()))
    if kind.startswith("char"):
        try:
            n = int(kind[4:])
        except ValueError:
            raise ValueError("char shingle kind must look like char3")
        cleaned = re.sub(r"\s+", " ", text.lower())
        if len(cleaned) < n:
            return {cleaned} if cleaned else set()
        return {cleaned[i : i + n] for i in range(len(cleaned) - n + 1)}
    raise ValueError(f"unknown shingle kind: {kind}")


class MinHasher:
    def __init__(self, num_hashes=64, seed=42, shingle_kind="word"):
        if num_hashes <= 0 or num_hashes > 512:
            raise ValueError("num_hashes must be 1..512")
        self.num_hashes = num_hashes
        self.shingle_kind = shingle_kind
        # Generate deterministic (a, b) pairs for universal hashing mod MERSENNE.
        self._params = []
        counter = 0
        while len(self._params) < num_hashes:
            digest = hashlib.blake2b(
                f"{seed}:{counter}".encode(), digest_size=16
            ).digest()
            a, b = struct.unpack("<QQ", digest)
            counter += 1
            a = (a % (MERSENNE - 1)) + 1
            b = b % MERSENNE
            self._params.append((a, b))

    def signature(self, text):
        """MinHash signature (tuple of ints) for the text's shingle set."""
        items = shingles(text, self.shingle_kind)
        if not items:
            return tuple([MERSENNE] * self.num_hashes)
        hashes = []
        for item in items:
            key = " ".join(item) if isinstance(item, tuple) else item
            hashes.append(_stable_hash64(key))
        sig = []
        for a, b in self._params:
            sig.append(min(((a * h + b) % MERSENNE) for h in hashes))
        return tuple(sig)


def estimate_jaccard(sig_a, sig_b):
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    return sum(1 for x, y in zip(sig_a, sig_b) if x == y) / float(len(sig_a))


def load_records(path, text_field="text"):
    if not os.path.isfile(path):
        raise ValueError(f"file not found: {path}")
    records = []
    if path.lower().endswith(".csv"):
        import csv

        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                records.append(float, row) if False else records.append(row)
        return records
    if path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("data", "records", "items"):
                if isinstance(data.get(key), list):
                    return data[key]
        raise ValueError("JSON file must be a list or {data: [...]}")
    with open(path, "r", encoding="utf-8-sig") as fh:
        for line_no, line in enumerate(fh, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                obj = {text_field: text}
            records.append(obj)
    return records


def _text_of(record, text_field):
    if isinstance(record, str):
        return record
    if isinstance(record, dict):
        value = record.get(text_field)
        if isinstance(value, str):
            return value
        return json.dumps(record, sort_keys=True)
    return str(record)


def cluster_records(records, *, text_field="text", threshold=0.8, num_hashes=64,
                    shingle_kind="word", seed=42):
    """Group records whose MinHash Jaccard estimate >= threshold.

    Returns {"clusters": [[index...], ...], "sizes": {...}, "pairs": [...]}.
    Each cluster lists record indices (sorted). Only clusters with >= 2 members
    are returned (singletons omitted).
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    hasher = MinHasher(num_hashes=num_hashes, seed=seed, shingle_kind=shingle_kind)
    signatures = [hasher.signature(_text_of(r, text_field)) for r in records]
    n = len(signatures)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pairs = []
    # Cap for speed: compare all pairs for moderate sizes.
    for i in range(n):
        for j in range(i + 1, n):
            sim = estimate_jaccard(signatures[i], signatures[j])
            if sim >= threshold:
                union(i, j)
                pairs.append({"a": i, "b": j, "jaccard": round(sim, 3)})
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    clusters = sorted([sorted(v) for v in groups.values() if len(v) > 1])
    return {"clusters": clusters, "pairs": pairs, "threshold": threshold}


def dedupe_clusters(records, clusters):
    """Return records keeping the first index of each cluster."""
    drop = set()
    for cluster in clusters:
        for idx in cluster[1:]:
            drop.add(idx)
    return [r for i, r in enumerate(records) if i not in drop], len(drop)


def cross_check(records_a, records_b, *, text_field="text", threshold=0.8, num_hashes=64,
                shingle_kind="word", seed=42):
    """Find records in A near-duplicating records in B."""
    hasher = MinHasher(num_hashes=num_hashes, seed=seed, shingle_kind=shingle_kind)
    sigs_a = [hasher.signature(_text_of(r, text_field)) for r in records_a]
    sigs_b = [hasher.signature(_text_of(r, text_field)) for r in records_b]
    matches = []
    for ia, sa in enumerate(sigs_a):
        for ib, sb in enumerate(sigs_b):
            sim = estimate_jaccard(sa, sb)
            if sim >= threshold:
                matches.append({"a": ia, "b": ib, "jaccard": round(sim, 3)})
    return matches
