"""Reproducibility manifests and stable dataset hashing."""
from __future__ import annotations
from dataclasses import asdict, is_dataclass
import hashlib
import json
import platform
from pathlib import Path
import sys
import numpy as np


SIMULATOR_VERSION = "0.2.0"


def _jsonable(value):
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def stable_config_hash(config) -> str:
    payload = json.dumps(_jsonable(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def observation_hash(observations) -> str:
    """Hash model-facing arrays only; latent evaluation truth is excluded."""
    digest = hashlib.sha256()
    for name in observations.__dataclass_fields__:
        value = getattr(observations, name)
        arr = np.ascontiguousarray(np.asarray(value))
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(arr.dtype).encode("ascii") + repr(arr.shape).encode("ascii"))
        digest.update(arr.tobytes())
    return digest.hexdigest()


def build_manifest(config, observations, *, split=None, code_revision: str | None = None):
    return {
        "simulator_version": SIMULATOR_VERSION,
        "config": _jsonable(config),
        "config_sha256": stable_config_hash(config),
        "observations_sha256": observation_hash(observations),
        "split": _jsonable(split) if split is not None else None,
        "seed": int(config.seed),
        "code_revision": code_revision,
        "runtime": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "claim_boundary": "synthetic-only; not real-world remote-sensing validation",
    }


def write_manifest(path: str | Path, manifest) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(_jsonable(manifest), indent=2, sort_keys=True) + "\n")
    return destination
