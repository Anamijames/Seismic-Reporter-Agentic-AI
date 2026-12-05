import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Never hit the network or rebuild an index from a test.
os.environ.setdefault("KML_SOURCE_MODE", "local")
os.environ.setdefault("QUERY_LOG_ENABLED", "false")
os.environ.setdefault("ENABLE_MLFLOW", "false")


@pytest.fixture(scope="session")
def kml_text():
    from src import config

    if not os.path.exists(config.KML_LOCAL_PATH):
        pytest.skip("all_month_age.kml is not available")
    with open(config.KML_LOCAL_PATH, "r", encoding="utf-8", errors="replace") as handle:
        return handle.read()


@pytest.fixture(scope="session")
def sample_docs(kml_text):
    from src import kml_feed

    return kml_feed.parse_kml(kml_text, max_docs=300)
