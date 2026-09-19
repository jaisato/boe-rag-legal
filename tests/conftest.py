"""Isolate test collection from deployment .env files and external backends."""
import tempfile
from pathlib import Path

import pytest

from boe_rag.config import Settings, get_settings


def pytest_configure(config):
    patch = pytest.MonkeyPatch()
    temporary = tempfile.TemporaryDirectory(prefix="boe_rag_tests_")
    config.add_cleanup(temporary.cleanup)
    config.add_cleanup(patch.undo)
    config.add_cleanup(get_settings.cache_clear)

    # api.py constructs settings during import, before ordinary fixtures run.
    patch.setitem(Settings.model_config, "env_file", None)
    for field in Settings.model_fields:
        patch.delenv(field.upper(), raising=False)
        patch.delenv(field.lower(), raising=False)
    root = Path(temporary.name)
    patch.setenv("DATA_DIR", str(root / "data"))
    patch.setenv("MODEL_CACHE_DIR", str(root / "models"))
    patch.setenv("CONFIG_DIR", str(Path(__file__).resolve().parents[1] / "configs"))
    patch.setenv("EMBEDDING_PROVIDER", "hash")
    patch.setenv("VECTOR_BACKEND", "memory")
    patch.setenv("LLM_PROVIDER", "none")
    get_settings.cache_clear()
