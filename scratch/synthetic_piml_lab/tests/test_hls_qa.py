import numpy as np
import pytest

from synthetic_piml_lab.hls_qa import decode_hls_fmask


def test_hls_v2_bit_layout_and_default_clear_policy():
    qa = np.asarray([0, 1, 2, 4, 8, 16, 32, 64, 128, 192, 255], dtype=np.float32)
    result = decode_hls_fmask(qa)

    np.testing.assert_array_equal(
        result["clear"],
        [True, True, False, False, False, False, True, True, True, False, False],
    )
    np.testing.assert_array_equal(
        result["aerosol_level"],
        [0, 0, 0, 0, 0, 0, 0, 2, 1, 3, -1],
    )
    assert result["cirrus_reserved"][1]
    assert not result["cloud"][1]  # bit 0 is reserved, not a cloud flag
    assert result["cloud"][2]
    assert result["adjacent_cloud_shadow"][3]
    assert result["cloud_shadow"][4]
    assert result["snow_ice"][5]
    assert result["water"][6]
    assert result["aerosol_code"][7] == 1  # qa=64: bits 01 = medium AOT
    assert result["aerosol_label"][7] == "medium"
    assert result["aerosol_code"][8] == 2  # qa=128: bits 10 = low AOT
    assert result["aerosol_label"][8] == "low"
    assert result["aerosol_label"][-1] is None
    assert result["nodata"][-1]
    assert not result["cloud"][-1]  # nodata bits are not interpreted as flags


def test_hls_v2_mask_policy_is_explicit_for_water_adjacency_and_aerosol():
    qa = np.asarray([32, 4, 64, 128, 192], dtype=np.uint8)
    default = decode_hls_fmask(qa)
    np.testing.assert_array_equal(default["clear"], [True, False, True, True, False])

    strict = decode_hls_fmask(
        qa, mask_water=True, mask_adjacent=True, max_aerosol_level=1)
    np.testing.assert_array_equal(strict["clear"], [False, False, False, True, False])

    permissive = decode_hls_fmask(
        qa, mask_water=False, mask_adjacent=False, max_aerosol_level=None)
    np.testing.assert_array_equal(permissive["clear"], [True, True, True, True, True])


@pytest.mark.parametrize("bad", [
    np.asarray([np.nan]),
    np.asarray([1.5]),
    np.asarray([-1]),
    np.asarray([256]),
])
def test_hls_fmask_rejects_invalid_values(bad):
    with pytest.raises(ValueError):
        decode_hls_fmask(bad)


def test_hls_fmask_rejects_invalid_policy_and_empty_input():
    with pytest.raises(ValueError, match="non-empty"):
        decode_hls_fmask(np.asarray([], dtype=np.uint8))
    with pytest.raises(ValueError, match="max_aerosol_level"):
        decode_hls_fmask(np.asarray([0], dtype=np.uint8), max_aerosol_level=4)
    with pytest.raises(ValueError, match="nodata_value"):
        decode_hls_fmask(np.asarray([0], dtype=np.uint8), nodata_value=256)
