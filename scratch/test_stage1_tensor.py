import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_tools import stage1_tensor as st  # noqa: E402


def _fixture_weather(tmp_path, corrupt=False):
    """Four synthetic batch manifests + one field payload each (1 location)."""
    wd = tmp_path / "weather"
    wd.mkdir(parents=True)
    specs = {
        "archive_era5": ("daily", ["2020-01-01", "2020-01-02"],
                         {"temperature_2m_max": [18.0, 19.0],
                          "temperature_2m_min": [9.0, 10.0],
                          "temperature_2m_mean": [13.0, 14.0],
                          "precipitation_sum": [0.0, 1.0],
                          "et0_fao_evapotranspiration": [2.0, 2.1],
                          "shortwave_radiation_sum": [10.0, 11.0],
                          "wind_speed_10m_mean": [8.15, 8.25]}),
        "archive_era5_land": ("daily", ["2020-01-01", "2020-01-02"],
                              {"temperature_2m_max": [17.0, 18.0]}),
        "archive_ecmwf_ifs": ("daily", ["2020-01-01", "2020-01-02"],
                              {"temperature_2m_mean": [12.0, 13.0]}),
        "previous_runs_ecmwf_ifs": (
            "hourly", ["2025-10-01T00:00", "2025-10-01T01:00"],
            {f"{b}_previous_day{n}": [20.0 + n, 21.0 + n]
             for b in st.FC_BASE for n in range(1, 8)}),
    }
    from local_tools.common import sha256_file
    for pname, (section, times, vars_) in specs.items():
        d = wd / "field_184" / pname
        d.mkdir(parents=True)
        fp = d / "payload.json"
        units = {k: ("m/s" if k.startswith("wind_speed_10m") else "unit")
                 for k in vars_}
        payload = {"timezone": "UTC", section: dict(time=times, **vars_),
                   f"{section}_units": units}
        fp.write_text(json.dumps(payload))
        h = sha256_file(fp)
        if corrupt and pname == "archive_era5":
            h = "0" * 64
        rec = {"field": 184, "lat": 31.0, "lon": 48.0, "file": str(fp), "sha256": h,
               "date_min": times[0], "date_max": times[-1]}
        (wd / f"{pname}_batch_manifest.json").write_text(json.dumps(
            {"n_locations": 1, "records": [rec]}))
    return wd


def test_keating_ft_cardinal_temperatures():
    ft = st.keating_ft(np.array([8.0, 9.0, 20.0, 32.0, 45.0, 46.0]))
    assert ft[0] == 0 and ft[1] == 0 and ft[3] == pytest.approx(1.0)
    assert ft[4] == 0 and ft[5] == 0
    assert 0 < ft[2] < 1


def test_verify_fetch_manifests_pass_and_fail(tmp_path):
    wd = _fixture_weather(tmp_path)
    recs = st.verify_fetch_manifests(wd, {184}, expected_fields=1)
    assert set(recs[184]) == set(st.PASSES)
    bad = _fixture_weather(tmp_path / "bad", corrupt=True)
    with pytest.raises(SystemExit, match="SHA256 mismatch"):
        st.verify_fetch_manifests(bad, {184}, expected_fields=1)


def test_time_axis_rejects_gaps_and_manifest_range_mismatch():
    rec = {"date_min": "2020-01-01", "date_max": "2020-01-03"}
    with pytest.raises(SystemExit, match="non-contiguous"):
        st._validate_time_axis(["2020-01-01", "2020-01-03"], rec,
                               "daily", "archive_era5", 184)
    with pytest.raises(SystemExit, match="coverage disagrees"):
        st._validate_time_axis(["2020-01-01", "2020-01-02"], rec,
                               "daily", "archive_era5", 184)


def test_forecast_boundary_must_match_across_fields():
    def record(first):
        times = [first, "2025-10-01T01:00"]
        values = [20.0, 21.0]
        payload = {"hourly": {"time": times,
                              "temperature_2m_previous_day1": values}}
        return {"previous_runs_ecmwf_ifs": {"payload": payload}}
    with pytest.raises(SystemExit, match="inconsistent forecast boundary"):
        st.forecast_boundary({1: record("2025-10-01T00:00"),
                              2: record("2025-10-01T01:00")})


def test_forecast_builder_rejects_all_null_daily_lead():
    hourly = {"time": ["2025-10-01T00:00", "2025-10-01T01:00"]}
    for base in st.FC_BASE:
        for lead in range(1, 8):
            hourly[f"{base}_previous_day{lead}"] = [None, None]
    rec = {"previous_runs_ecmwf_ifs": {"payload": {"hourly": hourly}}}
    with pytest.raises(SystemExit, match="no finite value"):
        st.build_forecast(rec)


def test_forecast_builder_allows_per_lead_leading_edge_absence():
    dates = [f"2025-10-0{d}T00:00" for d in range(1, 8)]
    hourly = {"time": dates}
    for base in st.FC_BASE:
        for lead in range(1, 8):
            hourly[f"{base}_previous_day{lead}"] = [
                20.0 + lead if i + 1 >= lead else None for i in range(7)
            ]
    rec = {"previous_runs_ecmwf_ifs": {"payload": {"hourly": hourly}}}
    out = st.build_forecast(rec)
    grid = out["temperature"]
    for j in range(7):
        assert np.isnan(grid[:j, j]).all()      # leading edge is absent, not filled
        assert np.isfinite(grid[j:, j]).all()    # covered range is complete


def test_forecast_builder_rejects_gap_after_first_valid_day():
    dates = [f"2025-10-0{d}T00:00" for d in range(1, 8)]
    hourly = {"time": dates}
    for base in st.FC_BASE:
        for lead in range(1, 8):
            vals = [20.0 for _ in range(7)]
            if lead == 2:
                vals[1] = None  # gap after the first valid day (index 0)
            hourly[f"{base}_previous_day{lead}"] = vals
    rec = {"previous_runs_ecmwf_ifs": {"payload": {"hourly": hourly}}}
    with pytest.raises(SystemExit, match="gap after its first valid day"):
        st.build_forecast(rec)


def test_observation_valid_fraction_is_bounded():
    row = {"date": "2020-01-05", "sensor": "L30", "SAVI": 0.4,
           "EVI2": 0.5, "NDMI": 0.2, "valid_frac": 1.2,
           "BT_K": 288.0, "RENDVI": np.nan}
    with pytest.raises(SystemExit, match="valid_frac must be a fraction"):
        st.collapse_observations([row])


def test_duplicate_same_sensor_observation_is_rejected():
    row = {"date": "2020-01-05", "sensor": "L30", "SAVI": 0.4,
           "EVI2": 0.5, "NDMI": 0.2, "valid_frac": 1.0,
           "BT_K": 288.0, "RENDVI": np.nan}
    with pytest.raises(SystemExit, match="duplicate observation"):
        st.collapse_observations([row, dict(row)])


def test_collapse_same_day_dual_sensors():
    rows = [
        {"date": "2020-01-05", "sensor": "L30", "SAVI": 0.4, "EVI2": 0.5, "NDMI": 0.2,
         "valid_frac": 1.0, "BT_K": 288.0, "RENDVI": np.nan},
        {"date": "2020-01-05", "sensor": "S30", "SAVI": 0.6, "EVI2": 0.7, "NDMI": 0.3,
         "valid_frac": 0.9, "BT_K": np.nan, "RENDVI": 0.05},
    ]
    out = st.collapse_observations(rows)
    assert out["sources"][0] == "L30|S30" and out["sensor_count"][0] == 2
    assert out["SAVI"][0] == pytest.approx(0.5)
    assert out["BT_K"][0] == pytest.approx(288.0)
    assert out["RENDVI"][0] == pytest.approx(0.05)


def test_build_requires_hashed_observation_provenance(tmp_path):
    import pandas as pd
    wd = _fixture_weather(tmp_path)
    csv = tmp_path / "field_timeseries.csv"
    pd.DataFrame([{"field": 184, "date": "2020-01-01", "sensor": "L30", "SAVI": 0.4,
                   "EVI2": 0.5, "NDMI": 0.2, "valid_frac": 1.0, "BT_K": 288.0,
                   "RENDVI": np.nan}]).to_csv(csv, index=False)
    with pytest.raises(SystemExit, match="missing field-timeseries provenance"):
        st.build(str(csv), str(wd), str(tmp_path / "out"), {184}, expected_fields=1)


def test_build_rejects_observation_csv_hash_mismatch(tmp_path):
    import pandas as pd
    wd = _fixture_weather(tmp_path)
    csv = tmp_path / "field_timeseries.csv"
    pd.DataFrame([{"field": 184, "date": "2020-01-01", "sensor": "L30", "SAVI": 0.4,
                   "EVI2": 0.5, "NDMI": 0.2, "valid_frac": 1.0, "BT_K": 288.0,
                   "RENDVI": np.nan}]).to_csv(csv, index=False)
    (tmp_path / "run_manifest.json").write_text(json.dumps({
        "csv_sha256": "0" * 64, "n_rows": 1, "fields": [184]
    }))
    with pytest.raises(SystemExit, match="hash does not match"):
        st.build(str(csv), str(wd), str(tmp_path / "out"), {184}, expected_fields=1)


def test_build_writes_tensor_and_structural_labels(tmp_path):
    import pandas as pd
    wd = _fixture_weather(tmp_path)
    csv = tmp_path / "field_timeseries.csv"
    pd.DataFrame([{"field": 184, "date": "2020-01-01", "sensor": "L30", "SAVI": 0.4,
                   "EVI2": 0.5, "NDMI": 0.2, "valid_frac": 1.0, "BT_K": 288.0,
                   "RENDVI": np.nan}]).to_csv(csv, index=False)
    from local_tools.common import sha256_file
    (tmp_path / "run_manifest.json").write_text(json.dumps({
        "csv_sha256": sha256_file(csv), "n_rows": 1, "fields": [184]
    }))
    out = tmp_path / "tensor_out"
    m = st.build(str(csv), str(wd), str(out), {184}, expected_fields=1)
    d = np.load(out / "tensor.npz")
    assert m["forecast_boundary"] == "2025-10-01T00:00"
    # fixture has only pre-boundary daily dates: no w_fcst may leak into them
    assert set(d["f184_label"]) == {"causal_nowcast_early"}
    assert set(d["f184_fc_dates"]) == {"2025-10-01"}
    assert np.all(np.isnan(d["f184_s_prior"]))  # never filled
    assert np.all(np.isfinite(d["f184_agdd"]))
    assert (out / "tensor_manifest.json").exists() and (out / "tensor_qa.md").exists()


def test_build_daily_derives_fao56_u2_from_daily_mean():
    payload = {"daily": {
        "time": ["2024-06-01"],
        "temperature_2m_max": [42.0], "temperature_2m_min": [25.0],
        "temperature_2m_mean": [34.0], "precipitation_sum": [0.0],
        "et0_fao_evapotranspiration": [7.0], "shortwave_radiation_sum": [25.0],
        "wind_speed_10m_mean": [8.15],
    }}
    out = st.build_daily({"archive_era5": {"payload": payload}})
    assert out["wind10_mean_ms"][0] == pytest.approx(8.15)
    assert out["u2"][0] == pytest.approx(6.10, abs=0.01)


def test_verify_rejects_kmh_wind_unit(tmp_path):
    """Auditor H4: km/h must fail closed, never be treated as m s-1."""
    from local_tools.common import sha256_file
    wd = _fixture_weather(tmp_path / "kmh")
    mp = wd / "archive_era5_batch_manifest.json"
    manifest = json.loads(mp.read_text())
    rec = manifest["records"][0]
    fp = Path(rec["file"])
    payload = json.loads(fp.read_text())
    payload["daily_units"]["wind_speed_10m_mean"] = "km/h"
    fp.write_text(json.dumps(payload))
    rec["sha256"] = sha256_file(fp)
    mp.write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="expected m s-1"):
        st.verify_fetch_manifests(wd, {184}, expected_fields=1)


def test_build_daily_rejects_out_of_range_u2():
    payload = {"daily": {
        "time": ["2024-06-01"],
        "temperature_2m_max": [42.0], "temperature_2m_min": [25.0],
        "temperature_2m_mean": [34.0], "precipitation_sum": [0.0],
        "et0_fao_evapotranspiration": [7.0], "shortwave_radiation_sum": [25.0],
        "wind_speed_10m_mean": [100.0],
    }}
    with pytest.raises(SystemExit, match="u2 outside"):
        st.build_daily({"archive_era5": {"payload": payload}})
