import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from near_dedupe.cli import main
from near_dedupe.minhash import (
    MinHasher,
    cluster_records,
    cross_check,
    dedupe_clusters,
    estimate_jaccard,
    shingles,
)


class TestMinHash(unittest.TestCase):
    def test_shingles(self):
        self.assertEqual(shingles("Hello World", "unigram"), {"hello", "world"})
        self.assertEqual(shingles("a b c", "word"), {("a", "b"), ("b", "c")})
        self.assertEqual(len(shingles("abcdef", "char3")), 4)
        self.assertEqual(shingles("", "word"), set())
        with self.assertRaises(ValueError):
            shingles("x", "weird")

    def test_signature_deterministic_and_similarity(self):
        hasher = MinHasher(num_hashes=64, seed=1)
        a = hasher.signature("the quick brown fox jumps over the lazy dog")
        b = hasher.signature("the quick brown fox jumps over the lazy dog")
        self.assertEqual(a, b)
        self.assertEqual(estimate_jaccard(a, b), 1.0)
        c = hasher.signature("completely different text about sourdough bread baking")
        self.assertLess(estimate_jaccard(a, c), 0.3)
        near = hasher.signature("the quick brown fox jumps over the lazy cat")
        self.assertGreater(estimate_jaccard(a, near), 0.4)
        with self.assertRaises(ValueError):
            MinHasher(num_hashes=0)

    def test_cluster_and_dedupe(self):
        records = [
            {"text": "the quick brown fox jumps over the lazy dog"},
            {"text": "the quick brown fox jumps over the lazy cat"},
            {"text": "sourdough bread needs flour water salt starter"},
        ]
        result = cluster_records(records, threshold=0.5, num_hashes=64)
        self.assertEqual(result["clusters"], [[0, 1]])
        kept, removed = dedupe_clusters(records, result["clusters"])
        self.assertEqual(removed, 1)
        self.assertEqual(len(kept), 2)
        self.assertEqual(kept[0]["text"], records[0]["text"])

    def test_cross_check(self):
        a = [{"text": "the quick brown fox jumps over the lazy dog"}]
        b = [{"text": "sourdough bread"}, {"text": "the quick brown fox jumps over the lazy cat"}]
        matches = cross_check(a, b, threshold=0.5)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["b"], 1)
        with self.assertRaises(ValueError):
            cluster_records(a, threshold=0)
        with self.assertRaises(ValueError):
            cluster_records(a, threshold=1.5)


class TestCli(unittest.TestCase):
    def _write(self, tmp, name, records):
        path = os.path.join(tmp, name)
        with open(path, "w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")
        return path

    def test_scan_dedupe_cross(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = self._write(tmp, "data.jsonl", [
                {"text": "the quick brown fox jumps over the lazy dog"},
                {"text": "the quick brown fox jumps over the lazy cat"},
                {"text": "sourdough bread needs flour water salt starter"},
            ])
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["scan", data, "--threshold", "0.5", "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["clusters"], [[0, 1]])

            out = os.path.join(tmp, "clean.jsonl")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["dedupe", data, "--out", out, "--threshold", "0.5", "--json"])
            self.assertEqual(rc, 0)
            summary = json.loads(buf.getvalue())
            self.assertEqual(summary["removed"], 1)
            with open(out, encoding="utf-8") as fh:
                self.assertEqual(len(fh.read().strip().splitlines()), 2)

            other = self._write(tmp, "other.jsonl", [
                {"text": "the quick brown fox jumps over the lazy cat"},
            ])
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["cross", data, other, "--threshold", "0.5", "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["match_count"], 2)

            rc = main(["scan", os.path.join(tmp, "missing.jsonl")])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
