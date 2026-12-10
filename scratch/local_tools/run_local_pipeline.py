#!/usr/bin/env python
"""
Local pipeline orchestrator for the owner workstation (geo env).

Runs read-only steps in order. Stage-1 weather fetch is included only if explicitly
requested (`--with-weather`) and ONLY after the recorded G1 Option A authorization.
Outputs land in git-ignored `scratch/results/local_run/`.
"""
import argparse
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent


def run(module, argv):
    import importlib
    sys.path.insert(0, str(TOOLS))
    mod = importlib.import_module(module)
    print(f"\n=== {module} {' '.join(argv)} ===")
    return mod.main(argv)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="inventory,timeseries,gap,scatter,bt",
                    help="comma list: inventory,timeseries,gap,scatter,bt,fit,figure-manifest")
    ap.add_argument("--zarr", default="/home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr")
    ap.add_argument("--roi", default="/home/mahdi/RS/Thesis/Data/RoI/Farms_subset.geojson")
    ap.add_argument("--fields", default=None)
    ap.add_argument("--max-fields", type=int, default=None)
    ap.add_argument("--out-dir", default="scratch/results/local_run")
    args = ap.parse_args(argv)
    # The Stage-0 fixture is schema/metadata-only, never a time-series input.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from synthetic_piml_lab.make_stage0_fixture import reject_fixture_path
    reject_fixture_path(args.zarr)
    common = ["--zarr", args.zarr]
    roi = ["--roi", args.roi]
    fields = (["--fields", args.fields] if args.fields else []) + (["--max-fields", str(args.max_fields)] if args.max_fields else [])
    for step in [s.strip() for s in args.steps.split(",") if s.strip()]:
        out = ["--out-dir", str(Path(args.out_dir) / step)]
        if step == "inventory":
            run("inventory", common + out + ["--hash-sample"])
        elif step == "timeseries":
            run("field_timeseries", common + roi + fields + out)
        elif step == "gap":
            run("gap_validity", common + out)
        elif step == "scatter":
            run("dual_sensor_scatter", common + out)
        elif step == "bt":
            run("thermal_bt", common + roi + fields + out)
        elif step == "fit":
            ts = Path(args.out_dir) / "timeseries" / "field_timeseries.csv"
            if not ts.exists():
                raise SystemExit(f"fit needs {ts}; run timeseries step first")
            # fit first field from CSV as smoke; owner can run pissm_fit.py per field
            import pandas as pd
            df = pd.read_csv(ts)
            f = int(df["field"].iloc[0])
            out_file = Path(args.out_dir) / "fit" / f"field_{f}_L30.json"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            run("pissm_fit", ["--csv", str(ts), "--field", str(f), "--sensor", "L30", "--out", str(out_file)])
        elif step == "figure-manifest":
            run("figure_manifest", ["--out-dir", args.out_dir, "--title", "PINN local run — synthetic-claim-boundary applies"])
        else:
            raise SystemExit(f"unknown step: {step}")
    print("\nDONE — outputs are git-ignored local artifacts; claim level stays L2.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
