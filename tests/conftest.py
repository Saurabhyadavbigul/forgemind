from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Tests always run fully offline and deterministic.
os.environ.update({"FM_EMBEDDER": "hashing", "FM_RERANKER": "lexical", "FM_LLM_PROVIDER": "offline"})

from forgemind.config import get_settings  # noqa: E402


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fm")
    get_settings.cache_clear()
    return replace(get_settings(), docs_dir=ROOT / "data" / "sample_docs", index_dir=tmp / "index",
                   metrics_db=tmp / "metrics.sqlite", embedder="hashing", reranker="lexical",
                   llm_provider="offline")


@pytest.fixture(scope="session")
def engine(settings):
    from forgemind.agent.pipeline import ForgeMind
    return ForgeMind.from_settings(settings)
