"""Geometry regression tests for the RADIANT split proposal."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import pytest
from shapely.geometry import Polygon, box, mapping
AUX = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUX))
import propose_split_blocks as split

FOUR = {"train": 0, "calibration": 1, "validation": 2, "test": 3}

def feature(fid, geom):
    return {"type": "Feature", "properties": {"OGC_FID": fid, "unused": "ignored"}, "geometry": mapping(geom)}

def _square(x0_m, y0_m=0.0, side_m=500.0):
    """Square of `side_m` offset by metres from (48E, 31N); exact size is not asserted."""
    return box(48 + x0_m / 95410, 31 + y0_m / 110860, 48 + (x0_m + side_m) / 95410, 31 + (y0_m + side_m) / 110860)

def _row_doc(count, step_m=600.0):
    """`count` squares in a west-to-east row, ids from 184, 100 m gaps at the default step."""
    return {"type": "FeatureCollection", "features": [feature(184 + i, _square(i * step_m)) for i in range(count)]}

def test_project_complete_polygon_and_ignore_attributes():
    doc = {"type": "FeatureCollection", "features": [feature(184, box(48.0, 31.0, 48.001, 31.001))]}
    polygons, centroids = split.load_projected_farms(doc)
    assert polygons[184].area > 0 and centroids[184][0] > 0

def test_polygon_distance_is_edge_to_edge():
    distance, pair = split.minimum_polygon_distance({184: box(0,0,10,10), 185: box(30,0,40,10)}, [184], [185])
    assert distance == pytest.approx(20.0) and pair == (184,185)

def test_reject_duplicate_farm_ids():
    geom = box(48.0, 31.0, 48.001, 31.001)
    doc = {"type": "FeatureCollection", "features": [feature(184, geom), feature(184, geom)]}
    with pytest.raises(ValueError, match="Duplicate OGC_FID"):
        split.load_projected_farms(doc)

def test_reject_invalid_polygon():
    geom = Polygon([(48,31),(48.001,31.001),(48,31.001),(48.001,31),(48,31)])
    doc = {"type": "FeatureCollection", "features": [feature(184, geom)]}
    with pytest.raises(ValueError, match="invalid polygon"):
        split.load_projected_farms(doc)

def test_embargo_check_lists_every_violating_pair():
    polygons = {184: box(0,0,10,10), 185: box(30,0,40,10), 186: box(20,0,25,10), 187: box(100,0,110,10)}
    groups = {"calibration": [184, 185], "test": [186, 187]}
    report = split.embargo_check(polygons, groups, 50.0)
    pair = report["per_partition_pair"]["calibration_to_test"]
    assert report["cross_partition_farm_pairs_checked"] == 4
    assert pair["farm_pairs_checked"] == 4 and pair["violating_pair_count"] == 2
    # Both offending farm pairs are kept, closest first; the closest alone would hide one.
    assert pair["violations"] == [{"farm_ids": [185, 186], "distance_m": 5.0},
                                  {"farm_ids": [184, 186], "distance_m": 10.0}]
    assert report["violating_pair_count"] == 2 and report["compliant"] is False
    assert split.embargo_check(polygons, groups, 5.0)["compliant"] is True

def test_build_proposal_never_authorizes_and_counts_every_pair():
    proposal = split.build_proposal(
        _row_doc(8), roi="farms.geojson", geometry_sha256="0"*64, embargo_m=250.0, embargo_note="",
        variant="test", block_assignment={"buffer": [], 0: [184, 185], 1: [186, 187],
                                          2: [188, 189], 3: [190, 191]},
        partitions=FOUR, partition_years=split.PARTITION_YEARS)
    assert proposal["owner_authorized"] is False and proposal["locked"] is False
    assert proposal["embargo_check"] == {"cross_partition_farm_pairs_checked": 24,
                                         "violating_pair_count": 3, "compliant": False}
    # Pair keys follow the alphabetical partition order, e.g. calibration_to_train.
    assert set(proposal["embargo_violations"]) == {"calibration_to_train", "calibration_to_validation",
                                                   "test_to_validation"}
    assert proposal["embargo_violations"]["calibration_to_train"] == [
        {"farm_ids": [185, 186], "distance_m": pytest.approx(100.0, abs=1.0)}]

def test_buffer_farms_restore_the_embargo_and_belong_to_no_partition():
    # One buffer farm at each of the three block boundaries; without them every boundary is 100 m.
    buffered = {"buffer": [186, 189, 192], 0: [184, 185], 1: [187, 188], 2: [190, 191], 3: [193, 194]}
    proposal = split.build_proposal(
        _row_doc(11), roi="farms.geojson", geometry_sha256="0"*64, embargo_m=250.0, embargo_note="",
        variant="test", block_assignment=buffered, partitions=FOUR, partition_years=split.PARTITION_YEARS)
    assert proposal["embargo_compliant"] is True and proposal["embargo_violations"] == {}
    assert proposal["buffer_farms"] == [186, 189, 192]
    used = sorted(f for part in proposal["partitions"].values() for f in part["farm_ids"])
    assert sorted(used + proposal["buffer_farms"]) == list(range(184, 195))

def test_assignment_must_cover_each_farm_exactly_once():
    for assignment in ({"buffer": [], 0: [184, 185], 1: [186, 187], 2: [188, 189], 3: [190]},   # 191 missing
                       {"buffer": [], 0: [184, 185], 1: [186, 187], 2: [188, 189], 3: [190, 190]}):  # twice
        with pytest.raises(ValueError, match="exactly once"):
            split.build_proposal(
                _row_doc(8), roi="farms.geojson", geometry_sha256="0"*64, embargo_m=250.0,
                embargo_note="", variant="test", block_assignment=assignment,
                partitions=FOUR, partition_years=split.PARTITION_YEARS)

def test_main_writes_an_unauthorized_proposal_and_fails_closed(tmp_path, monkeypatch, capsys):
    roi = tmp_path / "farms.geojson"
    roi.write_text(json.dumps(_row_doc(8)))
    monkeypatch.setattr(split, "VARIANTS",
                        {"tiny": {"buffer": [], 0: [184, 185], 1: [186, 187], 2: [188, 189], 3: [190, 191]}})
    out = tmp_path / "proposal.json"
    code = split.main(["--roi", str(roi), "--out", str(out), "--embargo-m", "250",
                       "--variant", "tiny", "--embargo-note", "owner decision: test"])
    payload = json.loads(out.read_text())
    assert code == 1 and payload["embargo_compliant"] is False
    assert payload["owner_authorized"] is False and payload["locked"] is False
    assert payload["embargo_note"] == "owner decision: test"
    assert "250 m embargo compliant=False (3 of 24 cross-partition farm pairs violate)" in capsys.readouterr().out
    assert split.main(["--roi", str(roi), "--out", str(out), "--embargo-m", "100", "--variant", "tiny"]) == 0
