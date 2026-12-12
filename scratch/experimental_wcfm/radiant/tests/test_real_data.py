"""Locked-split gate and per-farm chunk construction for the real-data path.

Synthetic scenes and weather stand in for the archive; the checks concern
which farms and years a partition source may read, never the values.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from radiant.real_data import (build_partition_source, locked_split_from_proposal,  # noqa: E402
                               partition_farms, year_window)
from radiant.tokens import HLS_BANDS, SceneObservation  # noqa: E402

YEARS = [2020, 2021, 2022, 2023]
PROPOSAL = {
    "schema_version": "radiant-split-proposal-v2", "owner_authorized": False, "locked": False,
    "geometry_sha256": "a" * 64, "embargo_m": 1.0,
    "embargo_check": {"compliant": True, "violating_pair_count": 0}, "embargo_violations": {},
    "partitions": {"calibration": {"farm_ids": [1, 2], "years": YEARS},
                   "train": {"farm_ids": [3, 4, 5], "years": [2020]},
                   "validation": {"farm_ids": [6, 7], "years": [2024]},
                   "test": {"farm_ids": [8, 9], "years": [2025]}},
}
H = W = 4
PROVENANCE = {"source": "synthetic-test", "manifest_sha256": "b" * 64, "fetched_utc": "2026-12-12T00:00:00Z",
              "coverage_start": "2020-01-01", "coverage_end": "2020-12-31"}


def locked(**changes):
    return {**PROPOSAL, "owner_authorized": True, "locked": True,
            "authorization_statement": "Owner: the four-block split is approved for training.",
            "authorized_by": "owner", **changes}


def test_flags_without_an_owner_statement_do_not_make_a_lock():
    with pytest.raises(PermissionError, match="authorization statement"):
        locked_split_from_proposal({**PROPOSAL, "owner_authorized": True, "locked": True})


def scene(date, clear=None):
    valid = np.ones((H, W), bool) if clear is None else clear
    reflectance = np.full((H, W, len(HLS_BANDS)), 0.2, dtype="float32")
    reflectance[~valid] = np.nan
    return SceneObservation(item_id=f"synthetic-{date}", date=date, product="L30", platform_id=0,
                            reflectance=reflectance, fmask=np.zeros((H, W), "uint8"),
                            sun_zenith_deg=np.full((H, W), 30.0), observed_view_zenith_deg=np.zeros((H, W)),
                            observed_view_azimuth_deg=np.zeros((H, W)), observed_sun_azimuth_deg=np.zeros((H, W)),
                            valid=valid, source_band_names=tuple(HLS_BANDS))


def weather():
    values = {"rad": 15.0, "tmin": 12.0, "tmax": 30.0, "tmean": 21.0, "precip": 0.0, "et0": 4.0, "u2": 2.0}
    daily = {key: np.full(366, value) for key, value in values.items()}
    daily["dates"] = np.array([str(np.datetime64("2020-01-01") + np.timedelta64(i, "D")) for i in range(366)])
    return daily


@pytest.mark.parametrize("authorized,locked_flag", [(False, False), (True, False), (False, True)])
def test_a_proposal_is_usable_only_when_the_owner_authorized_and_locked_it(authorized, locked_flag):
    with pytest.raises(PermissionError, match="not locked"):
        locked_split_from_proposal(locked(owner_authorized=authorized, locked=locked_flag))


def test_locked_proposal_gives_a_valid_disjoint_split():
    split = locked_split_from_proposal(locked()).validate()
    assert split.train_groups == ("farm_3", "farm_4", "farm_5") and split.train_indices == (3, 4, 5)
    assert split.validation_groups == ("farm_6", "farm_7") and split.test_groups == ("farm_8", "farm_9")
    assert split.train_years == (2020,) and split.validation_years == (2024,) and split.test_years == (2025,)
    assert split.owner_authorized and len(split.sha256()) == 64


def test_embargo_violation_or_foreign_schema_is_refused():
    with pytest.raises(RuntimeError, match="embargo"):
        locked_split_from_proposal(locked(embargo_check={"compliant": False, "violating_pair_count": 3}))
    with pytest.raises(RuntimeError, match="embargo"):
        locked_split_from_proposal(locked(embargo_violations={"train_to_test": [[3, 8]]}))
    with pytest.raises(RuntimeError, match="schema"):
        locked_split_from_proposal(locked(schema_version="radiant-split-proposal-v1"))


def test_partition_farms_do_not_imply_authorization():
    assert partition_farms(PROPOSAL, "test") == ((8, 9), (2025,))
    assert partition_farms(PROPOSAL, "train") == ((3, 4, 5), (2020,))
    with pytest.raises(ValueError):
        partition_farms(PROPOSAL, "holdout")


def test_year_window_covers_whole_calendar_years():
    assert year_window((2024,)) == ("2024-01-01", 366)
    assert year_window((2023, 2020, 2022, 2021)) == ("2020-01-01", 1461)
    with pytest.raises(ValueError):
        year_window((2020, 2022))
    with pytest.raises(ValueError):
        year_window(())


def test_partition_source_reads_only_its_own_farms_and_years():
    first_clear = np.ones((H, W), bool)
    first_clear[0, 0] = False                     # this pixel is never clear in the partition's scenes
    scenes = [scene("2020-03-01", first_clear), scene("2020-04-01", first_clear)]
    farms = (3, 4, 5, 8)                          # farm 8 belongs to the test partition
    source = build_partition_source(
        "train", PROPOSAL, scenes=scenes, farm_masks={fid: np.ones((H, W), bool) for fid in farms},
        weather_by_farm={fid: weather() for fid in farms},
        weather_provenance_by_farm={fid: dict(PROVENANCE) for fid in farms})
    assert source.farm_ids == (3, 4, 5) and sorted(source.farm_pixels) == [3, 4, 5]
    chunks = list(source)
    assert [str(np.asarray(c.group_id)[0]) for c in chunks] == ["farm_3", "farm_4", "farm_5"]
    assert all(np.asarray(c.token_mask).shape == (H * W - 1, 2) for c in chunks)
    assert list(source) == chunks and len(source) == 3      # re-iterable, same objects
    inventory = source.inventory()
    assert inventory["years"] == [2020] and inventory["scenes"] == 2 and inventory["pixels"] == 3 * (H * W - 1)
    assert all(row["dropped_without_clear_acquisition"] == 1 for row in inventory["farms"])
    assert all(np.asarray(c.weather).shape == (H * W - 1, 366, 7) for c in chunks)


def test_partition_source_refuses_scenes_of_other_years_and_unknown_farms():
    with pytest.raises(RuntimeError, match="exactly the years"):
        build_partition_source(
            "train", PROPOSAL, scenes=[scene("2021-03-01")], farm_masks={3: np.ones((H, W), bool)},
            weather_by_farm={3: weather()}, weather_provenance_by_farm={3: dict(PROVENANCE)})
    with pytest.raises(RuntimeError, match="no pixels or weather"):
        build_partition_source(
            "train", PROPOSAL, scenes=[scene("2020-03-01")], farm_masks={},
            weather_by_farm={}, weather_provenance_by_farm={})
