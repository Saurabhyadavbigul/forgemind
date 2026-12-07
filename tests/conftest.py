from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Tests always run fully offline and deterministic, independent of the user's
# .env (FM_SKIP_DOTENV) and of any FM_* variables in the shell (cleared here),
# e.g. FM_DEFECT_LABELS, FM_MIN_RELEVANCE or FM_CACHE_THRESHOLD.
for _key in [k for k in os.environ if k.startswith("FM_")]:
    del os.environ[_key]
os.environ.update({"FM_SKIP_DOTENV": "1", "FM_EMBEDDER": "hashing", "FM_RERANKER": "lexical",
                   "FM_LLM_PROVIDER": "offline"})

from forgemind.config import get_settings  # noqa: E402


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fm")
    get_settings.cache_clear()
    return replace(get_settings(), docs_dir=ROOT / "data" / "sample_docs", index_dir=tmp / "index",
                   metrics_db=tmp / "metrics.sqlite", embedder="hashing", reranker="lexical",
                   llm_provider="offline", work_orders_db=tmp / "work_orders.sqlite",
                   agent_db=tmp / "agent_sessions.sqlite")


@pytest.fixture(scope="session")
def engine(settings):
    from forgemind.agent.pipeline import ForgeMind
    return ForgeMind.from_settings(settings)
