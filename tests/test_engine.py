"""Engine results checked against Swiss Ephemeris data and classical rules."""
import ast
import json
import pathlib
import sys
from datetime import datetime, timedelta, timezone

import pytest

import astro_engine as e

JD = e.julian_day
SCRIPTS = pathlib.Path(e.__file__).parent


@pytest.fixture(autouse=True)
def builtin_backend(monkeypatch):
    """Always test the pure-Python path, even where pyswisseph is installed."""
    monkeypatch.setattr(e, "_HAS_SWE", False)


def sep(a, b):
    return abs(e.norm180(a - b))


# ── Ephemeris ────────────────────────────────────────────────────────────────

LIMITS_DEG = {"Sun": 0.03, "Moon": 0.1, "Mercury": 0.05, "Venus": 0.05, "Mars": 0.1,
              "Jupiter": 0.1, "Saturn": 0.1, "Uranus": 0.1, "Neptune": 0.05,
              "Pluto": 0.05, "North Node": 0.02, "Chiron": 0.3}


@pytest.mark.parametrize("body", LIMITS_DEG)
def test_positions_1950_2050(reference, body):
    worst = max(sep(e.tropical_longitudes(p["jd"])[body], p["lon"][body])
                for p in reference["positions"])
    assert worst < LIMITS_DEG[body]


def test_lilith(reference):
    worst = max(sep(e.black_moon_lilith(p["jd"])["longitude"], p["lon"]["Lilith"])
                for p in reference["positions"])
    assert worst < 0.2


def test_ayanamsha_and_angles(reference):
    assert max(abs(e.ayanamsha_lahiri(p["jd"]) - p["ayan"]) for p in reference["positions"]) < 0.02
    for a in reference["angles"]:
        asc, mc = e.ascendant_mc(a["jd"], a["lat"], a["lng"])
        assert sep(asc, a["asc"]) < 0.05 and sep(mc, a["mc"]) < 0.05


def test_pluto_has_retrograde_periods():
    speeds = [e.body_longitudes(JD(datetime(2024, m, 15)))[1]["Pluto"] for m in range(1, 13)]
    assert min(speeds) < 0 < max(speeds)


# J2000 RA/Dec, independent of the longitude table in the engine.
STARS = {"Regulus": (152.093, 11.967), "Spica": (201.298, -11.161), "Sirius": (101.287, -16.716),
         "Canopus": (95.988, -52.696), "Arcturus": (213.915, 19.182), "Vega": (279.235, 38.784),
         "Capella": (79.172, 45.998), "Rigel": (78.634, -8.202), "Procyon": (114.825, 5.225),
         "Betelgeuse": (88.793, 7.407), "Altair": (297.696, 8.868), "Aldebaran": (68.980, 16.509),
         "Antares": (247.352, -26.432), "Pollux": (116.329, 28.026), "Fomalhaut": (344.413, -29.622),
         "Deneb": (310.358, 45.280), "Algol": (47.042, 40.956), "Achernar": (24.429, -57.237),
         "Alcyone": (56.871, 24.105), "Alphecca": (233.672, 26.715), "Algorab": (187.466, -16.515),
         "Deneb Algedi": (326.760, -16.127), "Alkaid": (206.885, 49.313)}


def test_fixed_star_table():
    assert set(STARS) == set(e.FIXED_STARS)
    eps = 23.4393
    off = {}
    for star, (ra, dec) in STARS.items():
        lon = e._atan2(e._sin(ra) * e._cos(eps) + e._tan(dec) * e._sin(eps), e._cos(ra))
        if sep(e.FIXED_STARS[star]["lon"], lon) > 0.05:
            off[star] = round(e.norm180(e.FIXED_STARS[star]["lon"] - lon), 1)
    assert not off


def test_fixed_stars_precess():
    """Regulus crossed from Leo into Virgo in late 2011."""
    def regulus_orb(year):
        hits = e.fixed_star_conjunctions({"Sun": 150.0}, jd=JD(datetime(year, 12, 1)))
        return next(h["orb"] for h in hits if h["star"] == "Regulus")
    assert regulus_orb(2011) < 0.02
    assert regulus_orb(1950) > 0.8


# ── Divisional charts ────────────────────────────────────────────────────────

ARI, TAU, GEM, CAN, LEO, VIR, LIB, SCO, SAG, CAP, AQU, PIS = range(12)


@pytest.mark.parametrize("varga,sign,deg,expected", [
    ("D2", ARI, 1, LEO), ("D2", ARI, 16, CAN), ("D2", TAU, 1, CAN), ("D2", TAU, 16, LEO),
    ("D3", ARI, 11, LEO), ("D3", ARI, 21, SAG), ("D3", TAU, 1, TAU),
    ("D4", ARI, 8, CAN), ("D4", ARI, 29, CAP),
    ("D7", ARI, 1, ARI), ("D7", TAU, 1, SCO),
    ("D9", ARI, 1, ARI), ("D9", TAU, 1, CAP), ("D9", GEM, 1, LIB), ("D9", CAN, 1, CAN),
    ("D9", PIS, 29, PIS),
    ("D10", ARI, 4, TAU), ("D10", TAU, 1, CAP),
    ("D12", TAU, 3, GEM),
    ("D16", ARI, 1, ARI), ("D16", TAU, 1, LEO), ("D16", GEM, 1, SAG),
    ("D20", ARI, 1, ARI), ("D20", TAU, 1, SAG), ("D20", GEM, 1, LEO),
    ("D24", ARI, 1, LEO), ("D24", TAU, 1, CAN),
    ("D30", ARI, 1, ARI), ("D30", ARI, 6, AQU), ("D30", ARI, 12, SAG), ("D30", ARI, 20, GEM),
    ("D30", ARI, 27, LIB), ("D30", TAU, 1, TAU), ("D30", TAU, 6, VIR), ("D30", TAU, 15, PIS),
    ("D30", TAU, 22, CAP), ("D30", TAU, 27, SCO),
    ("D40", ARI, 1, TAU), ("D40", TAU, 0.1, LIB),
    ("D45", ARI, 0.1, ARI), ("D45", TAU, 0.1, LEO), ("D45", GEM, 0.1, SAG),
    ("D60", TAU, 0.1, TAU), ("D60", ARI, 0.6, TAU),
])
def test_varga_rules(varga, sign, deg, expected):
    got, within = e.varga_position(sign * 30 + deg, varga)
    assert e.SIGNS[got] == e.SIGNS[expected]
    assert 0 <= within < 30


def test_navamsa_is_continuous_through_the_zodiac():
    for k in range(108):
        assert e.varga_position((k + 0.5) * 10 / 3, "D9")[0] == k % 12


def test_navamsa_and_d9_agree_and_lagna_comes_from_the_ascendant(birth):
    nav = e.calculate_full_profile(dict(birth, mode="navamsa"))["navamsa"]
    d9 = e.calculate_full_profile(dict(birth, mode="varga", varga="D9"))["varga"]
    jd = JD(datetime(1990, 6, 15, 18, 30))
    asc = e.ascendant_mc(jd, birth["lat"], birth["lng"], e.ayanamsha_lahiri(jd))[0]
    want = e.SIGNS[int(asc / (10 / 3)) % 12]
    assert nav["navamsa_lagna"]["sign"] == d9["varga_lagna"] == want
    assert nav["planets"]["Moon"]["sign"] == d9["planets"]["Moon"]["sign"]


# ── Day / night ──────────────────────────────────────────────────────────────

def sun_is_up(jd, lat, lng):
    lon = e.tropical_longitudes(jd)["Sun"]
    eps = e.obliquity(jd - 2451543.5)
    dec = e._asin(e._sin(eps) * e._sin(lon))
    ha = e.gmst_deg(jd) + lng - e._ra_from_lon(lon, eps)
    return e._sin(lat) * e._sin(dec) + e._cos(lat) * e._cos(dec) * e._cos(ha) > 0


def test_sect_matches_the_sun_being_up():
    for day in range(0, 365, 30):
        for hour in range(24):
            t = datetime(1990, 1, 5, hour, 20) + timedelta(days=day)
            r = e.calculate_full_profile({
                "year": t.year, "month": t.month, "day": t.day, "hour": t.hour, "minute": t.minute,
                "lat": 40, "lng": -74, "tz": "UTC", "systems": ["western"]})
            want = "day" if sun_is_up(JD(t), 40, -74) else "night"
            assert r["special_points"]["part_of_fortune"]["sect"] == want, t
            assert e.horary(t, 40, -74)["day_chart"] is (want == "day"), t


# ── Returns and phases ───────────────────────────────────────────────────────

def at(text):
    return JD(datetime.strptime(text, "%Y-%m-%d %H:%M"))


def swept(body, jd):
    """Degrees the body covers in a minute, plus rounding slack."""
    return abs(e.body_longitudes(jd)[1][body]) / 1440 + 0.01


@pytest.mark.parametrize("planet", ["Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Chiron"])
def test_planetary_return_is_exact_and_first(planet):
    for year in range(1960, 2000, 8):
        natal_jd = JD(datetime(year, 6, 15, 12))
        natal = e.tropical_longitudes(natal_jd)[planet]
        target = year + {"Jupiter": 11, "Saturn": 29, "Chiron": 49}.get(planet, 1)
        r = e.planetary_return(natal_jd, planet, target, 40, -74)
        hit = at(r["return_moment_utc"])
        start = JD(datetime(target, 1, 1))
        assert hit >= start - 0.001
        assert sep(e.tropical_longitudes(hit)[planet], natal) < swept(planet, hit)
        # No earlier crossing: the signed offset keeps one sign until the hit.
        offs = [e.norm180(e.tropical_longitudes(start + d)[planet] - natal)
                for d in range(0, int(hit - start), 5)]
        assert not any(a * b < 0 and abs(a) < 90 for a, b in zip(offs, offs[1:]))


@pytest.mark.parametrize("day", [datetime(1990, 1, 1, 0, 30), datetime(1990, 7, 4, 12),
                                 datetime(1990, 12, 31, 23, 30)])
def test_solar_return_lands_on_the_birthday(day):
    r = e.solar_return(JD(day), 2025, 40, -74, natal_year=1990)
    hit = datetime.strptime(r["return_moment_utc"], "%Y-%m-%d %H:%M")
    assert abs((hit - day.replace(year=2025)).total_seconds()) < 2 * 86400
    assert sep(r["return_sun_lon"], r["natal_sun_lon"]) < 0.01


def test_lunar_return_is_in_the_requested_month():
    for d in range(28):
        natal_jd = JD(datetime(1990, 1, 1, 12) + timedelta(days=d))
        r = e.lunar_return(natal_jd, 2025, 5, 40, -74)
        hit = at(r["return_moment_utc"])
        assert JD(datetime(2025, 5, 1)) - .001 <= hit < JD(datetime(2025, 5, 29))
        assert sep(e.tropical_longitudes(hit)["Moon"], r["natal_moon_lon"]) < swept("Moon", hit)


def test_upcoming_moon_phases(reference):
    want = reference["moon_phases_2025"]
    start = JD(datetime(2025, 1, 1))
    got = e.upcoming_moon_phases(start, count=len(want))
    assert [g["phase"] for g in got] == [w["phase"] for w in want]
    assert max(abs(g["julian_day"] - w["jd"]) for g, w in zip(got, want)) < 0.02  # ~30 min
    for d in range(60):
        assert len(e.upcoming_moon_phases(start + d)) == 4


# ── Planetary hours ──────────────────────────────────────────────────────────

RULERS = ["Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Sun"]  # Mon..Sun


def test_planetary_hours_follow_the_weekday():
    for d in range(16, 23):  # 2025-06-16 is a Monday
        r = e.planetary_hours(JD(datetime(2025, 6, d, 12)), 40, 0, utc_offset=0)
        ruler = RULERS[datetime(2025, 6, d).weekday()]
        assert r["weekday_ruler"] == ruler
        assert r["hours"][0]["ruler"] == ruler
        assert len(r["hours"]) == 24
        # The 25th hour is the next day's first, so the sequence must join up.
        order = ["Saturn", "Jupiter", "Mars", "Sun", "Venus", "Mercury", "Moon"]
        nxt = order[(order.index(r["hours"][-1]["ruler"]) + 1) % 7]
        assert nxt == RULERS[(datetime(2025, 6, d).weekday() + 1) % 7]


def test_sunrise_and_sunset(reference):
    for x in reference["sun_rise_set"]:
        noon = JD(datetime(*x["date"], 12)) - x["lng"] / 360
        r = e.planetary_hours(noon, x["lat"], x["lng"])
        assert abs(r["sunrise_jd"] - x["rise_jd"]) < 2 / 1440
        assert abs(r["sunset_jd"] - x["set_jd"]) < 2 / 1440


def test_planetary_hours_use_the_local_date():
    # 02:00 UTC Tuesday is still Monday evening in Honolulu.
    r = e.calculate_full_profile({"year": 2025, "month": 6, "day": 16, "hour": 16, "lat": 21.3,
                                  "lng": -157.9, "tz": "Pacific/Honolulu", "mode": "planetary_hours"})
    assert r["planetary_hours"]["weekday_ruler"] == "Moon"
    assert r["planetary_hours"]["date_local"] == "2025-06-16"


def test_planetary_hours_polar_day():
    r = e.planetary_hours(JD(datetime(2025, 6, 21, 12)), 78, 15)
    assert r["hours"] == [] and "unavailable" in r


def test_horary_before_sunrise_belongs_to_the_previous_day():
    r = e.horary(datetime(2025, 6, 16, 1, 0), 51.5, 0.0, utc_offset=0)  # Monday 01:00
    assert r["weekday_ruler"] == "Sun"
    r = e.horary(datetime(2025, 6, 16, 12, 0), 51.5, 0.0, utc_offset=0)
    assert r["weekday_ruler"] == "Moon"


# ── Time handling ────────────────────────────────────────────────────────────

def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def test_horary_defaults_to_now_in_any_timezone(birth):
    r = e.calculate_full_profile(dict(birth, tz="Asia/Kolkata", mode="horary"))
    asked = datetime.strptime(r["horary"]["question_utc"], "%Y-%m-%d %H:%M:%S")
    assert abs((utcnow() - asked).total_seconds()) < 60


def test_horary_question_time_is_local(birth):
    r = e.calculate_full_profile(dict(birth, tz="Asia/Kolkata", mode="horary",
                                      question="Will it rain?", question_time="2025-01-01 12:00"))
    assert r["horary"]["question_utc"] == "2025-01-01 06:30:00"
    assert r["horary"]["question_text"] == "Will it rain?"


def test_unknown_timezone_is_an_error(birth):
    with pytest.raises(ValueError, match="America/New_Yrok"):
        e.calculate_full_profile(dict(birth, tz="America/New_Yrok"))


def test_unknown_birth_time_reports_no_rising_sign(birth):
    r = e.calculate_full_profile(dict(birth, time_known=False))
    assert r["summary"]["big_three"]["ascendant"] is None
    assert r["charts"]["western"]["big_three"]["rising"] is None
    assert r["navamsa"]["navamsa_lagna"]["sign"] is None


def test_unknown_birth_time_ignores_the_hour(birth):
    a = e.calculate_full_profile(dict(birth, time_known=False, hour=1))
    b = e.calculate_full_profile(dict(birth, time_known=False, hour=22))
    for r in (a, b):
        r.pop("input")
    assert a["charts"]["vedic"]["vimshottari_dasha"] == b["charts"]["vedic"]["vimshottari_dasha"]
    assert a["charts"]["bazi"]["four_pillars"] == b["charts"]["bazi"]["four_pillars"]


def test_now_is_read_per_call(birth, monkeypatch):
    monkeypatch.setattr(e, "_now", lambda: datetime(2031, 3, 1))
    r = e.calculate_full_profile(dict(birth, mode="transit"))
    assert r["_meta"]["computed_on"] == "2031-03-01"
    assert r["transits"]["transit_date"] == "2031-03-01"
    assert e.calculate_full_profile(birth)["charts"]["bazi"]["current_year"]["year"] == 2031


# ── Contract ─────────────────────────────────────────────────────────────────

MODES = {"natal": "charts", "transit": "transits", "synastry": "synastry",
         "compatibility": "compatibility", "composite": "composite",
         "astrocartography": "astrocartography", "horary": "horary", "event": "event_chart",
         "solar_return": "solar_return", "lunar_return": "lunar_return",
         "planetary_return": "planetary_return", "navamsa": "navamsa", "varga": "varga",
         "panchang": "panchang", "moon_phase": "moon_phase", "numerology": "numerology",
         "progressions": "progressions", "planetary_hours": "planetary_hours",
         "transit_natal_aspects": "transit_natal_aspects"}


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_returns_its_section(birth, mode):
    partner = {"year": 1985, "month": 3, "day": 22, "hour": 9, "lat": 51.5, "lng": -0.12,
               "tz": "Europe/London"}
    r = e.calculate_full_profile(dict(birth, mode=mode, partner=partner))
    assert r[MODES[mode]]
    assert '"error"' not in json.dumps(r, default=str)


def test_engine_imports_only_the_standard_library():
    tree = ast.parse((SCRIPTS / "astro_engine.py").read_text())
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert names - set(sys.stdlib_module_names) == {"swisseph"}  # optional, guarded by try
