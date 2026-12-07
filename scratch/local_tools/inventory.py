#!/usr/bin/env python
"""Read-only zarr inventory: shapes/chunks/dtypes/time ranges/attrs -> JSON+MD."""
import argparse
import sys
from pathlib import Path

try:
    from .common import DEFAULT_OUT, DEFAULT_ZARR, gap_stats, open_zarr, utc_now, git_sha, write_json, write_text
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import DEFAULT_OUT, DEFAULT_ZARR, gap_stats, open_zarr, utc_now, git_sha, write_json, write_text


def build_inventory(zarr_path, hash_sample=False):
    z = open_zarr(zarr_path)
    inv = {"created_utc": utc_now(), "git_sha": git_sha(), "zarr_path": str(zarr_path),
           "claim_level": "[design-only] inventory only — NOT a diagnostic", "groups": {}}
    for grp_name in ["L30", "S30"]:
        grp = z[grp_name]
        g = {}
        for key in ["time", "bands", "data", "fmask"]:
            if key not in grp:
                continue
            arr = grp[key]
            entry = {"shape": list(arr.shape), "dtype": str(arr.dtype),
                     "chunks": list(arr.chunks) if hasattr(arr, "chunks") else None,
                     "attrs": {k: str(v) for k, v in dict(arr.attrs).items()}}
            if key == "time":
                times = arr[:]
                entry["n_scenes"] = int(len(times))
                entry["date_min"] = str(times.min())
                entry["date_max"] = str(times.max())
                entry["gap_stats"] = gap_stats(times)
            if hash_sample and len(arr.shape) >= 1 and arr.shape[0] > 0:
                import hashlib
                h = hashlib.sha256()
                h.update(str(arr.shape).encode() + str(arr.dtype).encode())
                h.update(arr[0].tobytes()[:1024])
                h.update(arr[-1].tobytes()[:1024])
                entry["sha256_sample"] = h.hexdigest()
            g[key] = entry
        inv["groups"][grp_name] = g
    return inv


def to_markdown(inv):
    lines = ["# Zarr Inventory (read-only)", "", f"**Created:** {inv['created_utc']}  ",
             f"**git_sha:** `{inv['git_sha']}`  ", f"**Path:** `{inv['zarr_path']}`  ",
             f"**Claim level:** {inv['claim_level']}", ""]
    for grp, g in inv["groups"].items():
        lines.append(f"## {grp}")
        for key, e in g.items():
            lines.append(f"- `{key}`: shape={e['shape']}, dtype={e['dtype']}, chunks={e.get('chunks')}")
            if "date_min" in e:
                lines.append(f"  - scenes={e['n_scenes']}, {e['date_min']} → {e['date_max']}")
                lines.append(f"  - gap stats: {e['gap_stats']}")
            if e.get("attrs"):
                lines.append(f"  - attrs: `{e['attrs']}`")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zarr", default=DEFAULT_ZARR)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT / "inventory"))
    ap.add_argument("--hash-sample", action="store_true")
    args = ap.parse_args(argv)
    inv = build_inventory(args.zarr, args.hash_sample)
    out_dir = Path(args.out_dir)
    write_json(out_dir / "zarr_inventory.json", inv)
    write_text(out_dir / "zarr_inventory.md", to_markdown(inv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
