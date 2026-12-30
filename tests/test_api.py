"""REST contract tests."""
import pytest
import yaml
from fastapi.testclient import TestClient

import skills.astrology.scripts.api as api
from conftest import ROOT


@pytest.fixture
def client():
    return TestClient(api.app, raise_server_exceptions=False)


PARTNER = {"year": 1985, "month": 3, "day": 22, "hour": 9, "lat": 51.5, "lng": -0.12,
           "tz": "Europe/London"}


@pytest.mark.parametrize("mode", ["synastry", "compatibility", "composite"])
def test_universal_endpoint_accepts_a_partner(client, birth, mode):
    r = client.post("/chart", json=dict(birth, mode=mode, partner=PARTNER))
    assert r.status_code == 200 and mode in r.json()


def test_partner_is_required_where_needed(client, birth):
    assert client.post("/chart/synastry", json=birth).status_code == 422
    assert client.post("/chart", json=dict(birth, mode="synastry")).status_code == 400


def test_horary_receives_the_question(client, birth):
    r = client.post("/horary", json=dict(birth, question="Will it rain?",
                                         question_time="2025-01-01 12:00")).json()
    assert r["horary"]["question_text"] == "Will it rain?"
    assert r["horary"]["question_utc"] == "2025-01-01 17:00:00"


def test_a_supplied_hour_is_used(client, birth):
    del birth["time_known"]
    r = client.post("/chart/natal", json=birth).json()
    assert r["time_info"]["time_known"] is True
    assert r["_meta"]["birth_utc"] == "1990-06-15 18:30"
    del birth["hour"]
    r = client.post("/chart/natal", json=birth).json()
    assert r["time_info"]["time_known"] is False
    assert r["summary"]["big_three"]["ascendant"] is None


@pytest.mark.parametrize("bad", [
    {"month": 13}, {"month": 2, "day": 30}, {"hour": 25}, {"lat": 91}, {"lng": 181},
    {"tz": "America/New_Yrok"}, {"mode": "sinastry"}, {"systems": ["mayan"]},
    {"mode": "varga", "varga": "D11"}, {"mode": "planetary_return", "planet": "Vulcan"},
    {"mode": "transit", "transit_date": "tomorrow"}, {"mode": "horary", "question_time": "noon"},
])
def test_bad_input_is_a_client_error(client, birth, bad):
    r = client.post("/chart", json={**birth, **bad})
    assert r.status_code in (400, 422), r.text


def test_planet_and_varga_ignore_case(client, birth):
    r = client.post("/chart/planetary-return", json=dict(birth, planet="saturn", target_year=2019))
    assert r.json()["planetary_return"]["planet"] == "Saturn"
    assert client.post("/chart/varga", json=dict(birth, varga="d9")).json()["varga"]["varga"] == "D9"


def test_unexpected_errors_do_not_leak_details(client, birth, monkeypatch):
    def boom(_):
        raise RuntimeError("secret path /srv/x")
    monkeypatch.setattr(api.astro_engine, "calculate_full_profile", boom)
    r = client.post("/chart/natal", json=birth)
    assert r.status_code == 500 and "secret" not in r.text


def test_openapi_file_matches_the_models():
    spec = yaml.safe_load((ROOT / "openapi.yaml").read_text())["components"]["schemas"]
    documented = set(spec["BirthData"]["properties"]) | {"mode"}  # mode is declared on /chart
    assert documented == set(api.BirthData.model_fields)
    assert set(spec["PartnerData"]["properties"]) == set(api.PartnerData.model_fields)


def test_mcp_chart_uses_a_supplied_hour():
    import json
    chart = api._mcp_mod.get_astrology_chart
    r = json.loads(chart(1990, 6, 15, hour=14, minute=30, tz="America/New_York"))
    assert r["_meta"]["birth_utc"] == "1990-06-15 18:30"
    assert json.loads(chart(1990, 6, 15))["time_info"]["time_known"] is False
