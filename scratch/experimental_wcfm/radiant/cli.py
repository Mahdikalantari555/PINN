"""Small explicit CLI: twin smoke and real-data preflight only by default."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from .evaluation import real_data_preflight,write_blocked_report
from .simulator import generate_twin
from .data import validate_token_batch


def main(argv=None):
    p=argparse.ArgumentParser(prog="radiant")
    sub=p.add_subparsers(dest="command",required=True)
    twin=sub.add_parser("twin-smoke",help="generate an independent synthetic twin; no training")
    twin.add_argument("--pixels",type=int,default=4); twin.add_argument("--days",type=int,default=90)
    twin.add_argument("--seed",type=int,default=42)
    pre=sub.add_parser("real-preflight",help="check approved input file presence/hashes without reading labels")
    pre.add_argument("--manifest",required=True); pre.add_argument("--out",required=True)
    args=p.parse_args(argv)
    if args.command=="twin-smoke":
        data=generate_twin(args.pixels,args.days,args.seed); validate_token_batch(data.batch)
        print(json.dumps({"status":"OK","kind":"synthetic twin only","seed":data.seed,
                          "shape":list(data.batch.reflectance.shape),"claim":data.claim}))
        return 0
    manifest=json.loads(Path(args.manifest).read_text())
    result=real_data_preflight(manifest.get("required_paths",[]),manifest.get("expected_hashes",{}))
    write_blocked_report(args.out,result); print(json.dumps(result,indent=2))
    return 0 if result["status"]!="BLOCKED" else 2

if __name__=="__main__": raise SystemExit(main())
