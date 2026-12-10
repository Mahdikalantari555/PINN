import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from synthetic_piml_lab.metrics import average_precision, binary_metrics, regression_metrics
from synthetic_piml_lab.reconstruction import linear_interpolation_ndvi, persistence_ndvi


def test_regression_and_detection_metrics():
    result = regression_metrics([1, 2, 3], [1, 3, 2])
    assert result["n"] == 3
    assert np.isclose(result["mae"], 2 / 3)
    assert np.isclose(result["rmse"], np.sqrt(2 / 3))
    assert average_precision([1, 0, 1], [.9, .2, .8]) == 1.0
    assert binary_metrics([1, 0, 1], [.9, .2, .1])["f1"] > 0
    assert average_precision([0, 0], [.2, .1]) is None


def test_ndvi_reconstruction_baselines_fill_gaps_without_truth():
    # Blue, red, NIR; red/NIR chosen to produce a smooth NDVI trajectory.
    reflectance = np.zeros((1, 1, 5, 3), dtype=float)
    reflectance[..., 0] = .05
    reflectance[0, 0, :, 1] = [.2, .18, .16, .14, .12]
    reflectance[0, 0, :, 2] = [.4, .42, .44, .46, .48]
    mask = np.array([[[True, False, False, False, True]]])
    interp = linear_interpolation_ndvi(reflectance, mask)
    persist = persistence_ndvi(reflectance, mask)
    assert np.isfinite(interp).all()
    assert np.isfinite(persist).all()
    assert np.isclose(interp[0, 0, 2], (interp[0, 0, 0] + interp[0, 0, 4]) / 2)
    assert np.isclose(persist[0, 0, 3], interp[0, 0, 0])
