import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from valuation.data import FALLBACK_DATA, load_fundamentals  # noqa: E402
from valuation.dcf import Model  # noqa: E402
from valuation.history import build_history, derive_drivers  # noqa: E402


@pytest.fixture(scope="session")
def fundamentals():
    # hard-coded data only, so tests are deterministic and offline
    return load_fundamentals(use_cache=False)


@pytest.fixture(scope="session")
def history(fundamentals):
    return build_history(fundamentals)


@pytest.fixture(scope="session")
def drivers(history, fundamentals):
    return derive_drivers(history, fundamentals)


@pytest.fixture
def company():
    return copy.deepcopy(FALLBACK_DATA["COST"])


@pytest.fixture
def model(drivers, company):
    return Model(drivers, company, FALLBACK_DATA["risk_free_rate"])
