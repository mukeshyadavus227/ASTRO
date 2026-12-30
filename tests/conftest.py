import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "skills" / "astrology" / "scripts"))


@pytest.fixture(scope="session")
def reference():
    return json.loads((ROOT / "tests" / "data" / "reference.json").read_text())


@pytest.fixture
def birth():
    return {"year": 1990, "month": 6, "day": 15, "hour": 14, "minute": 30,
            "lat": 40.7128, "lng": -74.006, "tz": "America/New_York", "time_known": True}
