# near-dedupe

Find **near-duplicate** text records using MinHash + Jaccard similarity — zero
dependencies (Python 3.8+ stdlib only). Useful for cleaning training data and
for catching train/eval contamination that exact-match dedupe misses.

## How it works

- Tokenize text into lowercase word unigrams + bigrams (shingles).
- Compute a MinHash signature: for each of `num_hashes` permutations, keep the
  minimum hash of the shingle set (using 64-bit stable hashing).
- Estimate Jaccard similarity as the fraction of signature positions that
  match.
- Clusters/links records above `--threshold`; optionally report pairs only.

This is standard MinHash banding-style candidate filtering, implemented from
scratch in stdlib. Signatures are approximate: false negatives are possible
when similarity is close to the threshold; raise `num_hashes` for accuracy.

## Usage

```bash
# Find near-duplicate clusters in a JSONL file ("text" field)
python -m near_dedupe scan data.jsonl --threshold 0.8

# Remove near-duplicates, keeping first occurrence of each cluster
python -m near_dedupe dedupe data.jsonl --out clean.jsonl --threshold 0.8

# Check train vs eval for contamination
python -m near_dedupe cross train.jsonl eval.jsonl --threshold 0.75
```

Options: `--text-field` (default `text`), `--num-hashes` (default 64),
`--shingle` (`word`/`char3`, default `word`), `--json`.

## Honest scope

- MinHash estimates Jaccard similarity of shingle sets — it is not semantic
  similarity. Paraphrases with different wording won't match.
- Exact threshold behavior depends on shingle choice and `num_hashes`; the
  tool reports the estimated Jaccard for each cluster/pair so you can judge.
- Memory is O(records × num_hashes); fine for tens of thousands of short
  records, not huge corpora (no LSH banding index yet).

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover shingling, MinHash determinism, near-duplicate detection, clean
records being left alone, dedupe keeping first occurrences, cross-file
contamination reporting, and CLI exit codes.

## License

MIT
