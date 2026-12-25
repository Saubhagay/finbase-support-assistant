import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.chunker import chunk_all  # noqa: E402
from app.config import settings  # noqa: E402


@pytest.fixture(scope="session")
def chunks():
    return chunk_all(settings.data_dir, settings.chunk_size)
