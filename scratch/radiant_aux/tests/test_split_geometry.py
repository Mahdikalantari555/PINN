"""Geometry regression tests for the RADIANT split proposal."""
from __future__ import annotations
import sys
from pathlib import Path
import pytest
from shapely.geometry import Polygon, box, mapping
AUX = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUX))
import propose_split_blocks as split

def feature(fid, geom):
    return {"type": "Feature", "properties": {"OGC_FID": fid, "unused": "ignored"}, "geometry": mapping(geom)}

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
