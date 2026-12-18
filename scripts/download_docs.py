"""Download the pinned pandas and scikit-learn HTML docs into data/raw/.

Usage:
    python scripts/download_docs.py [--config configs/baseline.yaml] [--force]

Same as `ragdocs download`. The raw docs are never committed; this script
recreates them, and records each archive's SHA-256 in data/raw/<library>/MANIFEST.json.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragdocs.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["download", *sys.argv[1:]]))
