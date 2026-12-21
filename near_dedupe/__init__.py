"""MinHash near-duplicate detection for text records (stdlib only)."""
from .minhash import (  # noqa: F401
    MinHasher,
    cluster_records,
    cross_check,
    estimate_jaccard,
    load_records,
    shingles,
)

__version__ = "1.0.0"
