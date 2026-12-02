"""Configuration commune des tests."""
import importlib.util
import sys
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))


@pytest.fixture(scope="session")
def racine():
    return RACINE


@pytest.fixture(scope="session")
def module_signal():
    """Charge src/04_signal.py (son nom commence par un chiffre : import classique impossible)."""
    spec = importlib.util.spec_from_file_location("signal04", RACINE / "src" / "04_signal.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
