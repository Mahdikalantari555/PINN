import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_tools import field_timeseries as ft


def _mock_zarr(n_pixels=25):
    h = w = 5
    times = np.array(["2020-01-05", "2020-01-21"], dtype="datetime64[D]")
    l30 = np.zeros((2, len(ft.L30_BANDS), h, w), dtype=np.float32)
    s30 = np.zeros((2, len(ft.S30_BANDS), h, w), dtype=np.float32)
    for bands, arr in ((ft.L30_BANDS, l30), (ft.S30_BANDS, s30)):
        arr[:, bands.index("red")] = 0.1
        arr[:, bands.index("nir08")] = 0.5
        if "nir08a" in bands:
            arr[:, bands.index("nir08a")] = 0.5
        arr[:, bands.index("swir16")] = 0.2
    l30[:, ft.L30_BANDS.index("lwir11")] = 0.3
    s30[:, ft.S30_BANDS.index("rededge06")] = 0.3
    return {
        "L30": {"data": l30, "fmask": np.zeros((2, h, w), dtype=np.uint8), "time": times},
        "S30": {"data": s30, "fmask": np.zeros((2, h, w), dtype=np.uint8), "time": times},
    }


def test_field_timeseries_main_extracts_both_sensors_and_writes_provenance(tmp_path, monkeypatch):
    z = _mock_zarr()
    roi = pd.DataFrame({"OGC_FID": [184], "geometry": ["mock-polygon"]})
    monkeypatch.setattr(ft, "open_zarr", lambda path: z)
    monkeypatch.setattr(ft, "validate_zarr_grid", lambda zarr: (5, 5))
    monkeypatch.setattr(ft, "load_roi", lambda path: roi)
    monkeypatch.setattr(ft, "field_mask", lambda geom, erode_m, shape: np.ones(shape, dtype=bool))

    assert ft.main(["--zarr", "mock.zarr", "--roi", "mock.geojson",
                    "--out-dir", str(tmp_path)]) == 0
    csv = tmp_path / "field_timeseries.csv"
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    frame = pd.read_csv(csv)
    assert len(frame) == 4
    assert set(frame["sensor"]) == {"L30", "S30"}
    assert set(frame["field"]) == {184}
    assert manifest["n_rows"] == 4
    assert manifest["csv_sha256"]
    assert manifest["fields"] == [184]
    assert np.isfinite(frame["SAVI"]).all()
    assert np.isfinite(frame["NDMI"]).all()


def test_field_timeseries_refuses_empty_extraction(tmp_path, monkeypatch):
    z = _mock_zarr()
    roi = pd.DataFrame({"OGC_FID": [184], "geometry": ["mock-polygon"]})
    monkeypatch.setattr(ft, "open_zarr", lambda path: z)
    monkeypatch.setattr(ft, "validate_zarr_grid", lambda zarr: (5, 5))
    monkeypatch.setattr(ft, "load_roi", lambda path: roi)
    monkeypatch.setattr(ft, "field_mask", lambda geom, erode_m, shape: np.zeros(shape, dtype=bool))
    import pytest
    with pytest.raises(SystemExit, match="No field time-series rows were extracted"):
        ft.main(["--zarr", "mock.zarr", "--roi", "mock.geojson",
                 "--out-dir", str(tmp_path)])


def test_validate_zarr_grid_accepts_zarr_v3_arrays_without_len():
    from local_tools.common import validate_zarr_grid

    class ArrayV3:
        """zarr 3.x Array exposes .shape but no __len__ (regression guard)."""
        def __init__(self, shape):
            self.shape = shape

    z = {
        "L30": {"data": ArrayV3((2, 7, 100, 164)), "fmask": ArrayV3((2, 100, 164)), "time": ArrayV3((2,))},
        "S30": {"data": ArrayV3((2, 10, 100, 164)), "fmask": ArrayV3((2, 100, 164)), "time": ArrayV3((2,))},
    }
    assert validate_zarr_grid(z) == (100, 164)

    z["L30"]["time"] = ArrayV3((3,))
    import pytest
    with pytest.raises(ValueError, match="time length does not match"):
        validate_zarr_grid(z)


def test_validate_zarr_grid_rejects_spatial_shape_drift():
    from local_tools.common import validate_zarr_grid

    class Array:
        def __init__(self, shape):
            self.shape = shape
        def __len__(self):
            return self.shape[0]

    z = {
        "L30": {"data": Array((2, 7, 99, 164)), "fmask": Array((2, 99, 164)), "time": [1, 2]},
        "S30": {"data": Array((2, 10, 99, 164)), "fmask": Array((2, 99, 164)), "time": [1, 2]},
    }
    import pytest
    with pytest.raises(ValueError, match="differs from the audited grid"):
        validate_zarr_grid(z)
