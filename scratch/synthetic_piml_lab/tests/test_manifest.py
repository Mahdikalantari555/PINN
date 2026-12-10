import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from synthetic_piml_lab.manifest import build_manifest, observation_hash, stable_config_hash
from synthetic_piml_lab.simulator import SimulationConfig, generate_dataset


def test_manifest_hashes_are_reproducible_and_truth_independent():
    cfg = SimulationConfig(n_fields=2, pixels_per_field=3, days=60, seed=9)
    a = generate_dataset(cfg)
    b = generate_dataset(cfg)
    assert stable_config_hash(cfg) == stable_config_hash(cfg)
    assert observation_hash(a.observations) == observation_hash(b.observations)
    manifest = build_manifest(cfg, a.training_view())
    assert manifest["config_sha256"] == stable_config_hash(cfg)
    assert manifest["observations_sha256"] == observation_hash(a.observations)
    assert manifest["claim_boundary"].startswith("synthetic-only")
    assert "truth" not in manifest

def test_manifest_writer_creates_json(tmp_path):
    import json
    from synthetic_piml_lab.manifest import write_manifest
    cfg = SimulationConfig(n_fields=1, pixels_per_field=2, days=45, seed=3)
    bundle = generate_dataset(cfg)
    manifest = build_manifest(cfg, bundle.training_view())
    target = write_manifest(tmp_path / "nested" / "run.json", manifest)
    loaded = json.loads(target.read_text())
    assert loaded["config_sha256"] == manifest["config_sha256"]
    assert loaded["claim_boundary"].startswith("synthetic-only")
