import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

def test_per_pixel_ndvi_formula():
    red = np.array([0.1, 0.2])
    nir = np.array([0.5, 0.6])
    ndvi = (nir - red) / (nir + red)
    assert np.allclose(ndvi, [0.6666667, 0.5])
