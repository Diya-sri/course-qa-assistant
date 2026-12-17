import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SAMPLE_DIR = ROOT / "data" / "sample_lectures"


@pytest.fixture(scope="session")
def sample_dir() -> Path:
    return SAMPLE_DIR


@pytest.fixture(scope="session")
def lsa_index(sample_dir):
    from courseqa import build_index
    return build_index(sample_dir, embedder="lsa")
