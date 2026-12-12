"""Tests of the FAO-56 daily terms against the worked examples of Allen et al. (1998).

Reference values are the printed results of FAO Irrigation and Drainage Paper 56:
Example 2 (pressure), 3 (saturation vapour pressure), 5 and 18 (ea from relative
humidity), 8/17/18 (extraterrestrial radiation), 14 (wind height), 18 (the full
daily chain) and 20 (ea from dew point).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_tools import fao56_daily as f  # noqa: E402


def test_saturation_vapour_pressure_matches_example_3():
    assert f.saturation_vapour_pressure(24.5) == pytest.approx(3.075, abs=5e-4)
    assert f.saturation_vapour_pressure(15.0) == pytest.approx(1.705, abs=5e-4)
    # Eq. 12 uses the extremes, so es is above e° of the mean temperature (2.30 kPa here).
    assert f.mean_saturation_vapour_pressure(24.5, 15.0) == pytest.approx(2.39, abs=5e-3)


def test_pressure_matches_examples_2_and_18():
    assert f.atmospheric_pressure(1800.0) == pytest.approx(81.8, abs=0.1)
    assert f.atmospheric_pressure(100.0) == pytest.approx(100.1, abs=0.1)
    assert f.atmospheric_pressure(0.0) == pytest.approx(101.3, abs=0.01)


def test_actual_vapour_pressure_matches_examples_18_5_and_20():
    by_rh = f.vapour_pressure_from_relative_humidity(21.5, 12.3, 84, 63)
    assert by_rh == pytest.approx(1.409, abs=1e-3)
    assert f.vapour_pressure_from_relative_humidity(25.0, 18.0, 82, 54) == pytest.approx(1.70, abs=5e-3)
    assert f.vapour_pressure_from_dewpoint(14.8) == pytest.approx(1.68, abs=5e-3)
    # ea can never exceed es when it comes from relative humidity.
    assert by_rh < f.mean_saturation_vapour_pressure(21.5, 12.3)
    with pytest.raises(ValueError, match="relative humidity"):
        f.vapour_pressure_from_relative_humidity(25.0, 18.0, 110, 54)


def test_wind_speed_at_two_metres_matches_example_14():
    assert f.wind_speed_at_2m(3.2, 10.0) == pytest.approx(2.4, abs=0.01)   # printed to one decimal
    assert f.wind_speed_at_2m(10.0 / 3.6, 10.0) == pytest.approx(2.078, abs=1e-3)   # Example 18: 10 km/h at 10 m
    with pytest.raises(ValueError, match="height"):
        f.wind_speed_at_2m(3.2, 1.0)


@pytest.mark.parametrize("latitude,day,expected", [(-20.0, 246, 32.2), (13.73, 105, 38.06), (50.80, 187, 41.09)])
def test_extraterrestrial_radiation_matches_examples_8_17_and_18(latitude, day, expected):
    assert f.extraterrestrial_radiation(latitude, day) == pytest.approx(expected, abs=0.05)


def test_extraterrestrial_radiation_limiting_cases():
    days = np.arange(1, 366)
    assert (f.extraterrestrial_radiation(31.0, days) > 0).all()
    assert f.extraterrestrial_radiation(31.0, 355) < f.extraterrestrial_radiation(31.0, 172)   # winter < summer, north
    assert f.extraterrestrial_radiation(-31.0, 355) > f.extraterrestrial_radiation(-31.0, 172)  # reversed, south
    assert f.extraterrestrial_radiation(80.0, 355) == 0.0                                   # polar night
    assert f.extraterrestrial_radiation(80.0, 172) > 0.0                                    # polar day


def test_radiation_terms_match_example_18():
    ra = f.extraterrestrial_radiation(50.80, 187)
    assert f.clear_sky_radiation(ra, 100.0) == pytest.approx(30.90, abs=0.02)
    assert f.net_shortwave_radiation(22.07) == pytest.approx(17.00, abs=0.02)
    ea = f.vapour_pressure_from_relative_humidity(21.5, 12.3, 84, 63)
    rnl = f.net_longwave_radiation(21.5, 12.3, ea, 22.07, 30.90)
    assert rnl == pytest.approx(3.71, abs=0.02)
    assert f.net_radiation(22.07, rnl) == pytest.approx(13.28, abs=0.02)


def test_relative_shortwave_radiation_is_clipped_at_one():
    ea, args = 1.409, dict(tmax_c=21.5, tmin_c=12.3, rso_mj_m2_day=30.90)
    brighter = f.net_longwave_radiation(ea_kpa=ea, rs_mj_m2_day=45.0, **args)
    at_limit = f.net_longwave_radiation(ea_kpa=ea, rs_mj_m2_day=30.90, **args)
    assert brighter == pytest.approx(at_limit)
    # Humid air emits more longwave downward, so the net loss shrinks with ea.
    assert f.net_longwave_radiation(ea_kpa=2.0, rs_mj_m2_day=22.07, **args) < \
        f.net_longwave_radiation(ea_kpa=1.0, rs_mj_m2_day=22.07, **args)


def test_daily_chain_matches_example_18():
    terms = f.daily_et0_terms(latitude_deg=50.80, day_of_year=187, elevation_m=100.0, tmax_c=21.5, tmin_c=12.3,
                              rs_mj_m2_day=22.07, wind_speed_10m_m_s=10.0 / 3.6,
                              ea_kpa=f.vapour_pressure_from_relative_humidity(21.5, 12.3, 84, 63))
    assert terms["pressure_kpa"] == pytest.approx(100.1, abs=0.1)
    assert terms["es_kpa"] == pytest.approx(1.997, abs=1e-3)
    assert terms["u2_m_s"] == pytest.approx(2.078, abs=1e-3)
    assert terms["rn_mj_m2_day"] == pytest.approx(13.28, abs=0.02)
    assert terms["et0_mm_day"] == pytest.approx(3.9, abs=0.05)


def test_calm_wind_floor_and_non_negative_et0():
    common = dict(latitude_deg=31.0, day_of_year=15, elevation_m=6.0, tmax_c=17.0, tmin_c=4.0,
                  rs_mj_m2_day=9.0, ea_kpa=0.80, wind_speed_10m_m_s=0.0)
    floored, raw = f.daily_et0_terms(**common), f.daily_et0_terms(**common, min_u2_m_s=0.0)
    assert floored["u2_m_s"] == pytest.approx(0.5) and raw["u2_m_s"] == 0.0
    assert floored["et0_mm_day"] >= 0 and raw["et0_mm_day"] >= 0
    assert floored["et0_mm_day"] != pytest.approx(raw["et0_mm_day"])
