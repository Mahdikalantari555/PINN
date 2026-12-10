"""CLI: generate isolated synthetic splits, run comparisons, and compare runs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from .experiment import run_experiment
from .simulator import SimConfig, generate_dataset, save_dataset


def _parser():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    g=sub.add_parser("generate",help="generate one isolated synthetic split")
    g.add_argument("--output-dir",required=True); g.add_argument("--split",choices=["train","val","test"],default="train")
    g.add_argument("--farms",type=int,default=8); g.add_argument("--days",type=int,default=180)
    g.add_argument("--seed",type=int,default=42); g.add_argument("--cloud-probability",type=float,default=.24)
    g.add_argument("--interval-scale",type=float,default=1.0)
    r=sub.add_parser("run",help="run complete train/evaluate/visualize/report pipeline")
    r.add_argument("--output-dir",required=True); r.add_argument("--seed",type=int,default=42)
    r.add_argument("--train-farms",type=int,default=28); r.add_argument("--val-farms",type=int,default=8)
    r.add_argument("--test-farms",type=int,default=18); r.add_argument("--days",type=int,default=210)
    r.add_argument("--epochs",type=int,default=18); r.add_argument("--label-fraction",type=float,default=.12)
    r.add_argument("--cloud-probability",type=float,default=.24); r.add_argument("--interval-scale",type=float,default=1.0)
    r.add_argument("--feature-ablation",choices=["full","no_weather","no_moisture","no_thermal","optical_only"],default="full")
    r.add_argument("--ablation-suite",action="store_true",help="also train feature-ablation GRUs")
    c=sub.add_parser("compare",help="make a compact comparison table from completed runs")
    c.add_argument("runs",nargs="+",help="run directories containing metrics.json")
    c.add_argument("--output",required=True)
    return p


def main(argv=None):
    args=_parser().parse_args(argv)
    if args.command=="generate":
        cfg=SimConfig(n_farms=args.farms,n_days=args.days,seed=args.seed,split=args.split,
                      cloud_probability=args.cloud_probability,observation_interval_scale=args.interval_scale)
        ds=generate_dataset(cfg); save_dataset(ds,args.output_dir)
        print(f"saved isolated inputs + ground truth under {args.output_dir}")
        return 0
    if args.command=="run":
        result=run_experiment(output_dir=args.output_dir,seed=args.seed,
            train_farms=args.train_farms,val_farms=args.val_farms,test_farms=args.test_farms,
            n_days=args.days,epochs=args.epochs,label_fraction=args.label_fraction,
            cloud_probability=args.cloud_probability,interval_scale=args.interval_scale,
            ablation_suite=args.ablation_suite,feature_ablation=args.feature_ablation)
        print(f"completed synthetic-only experiment in {result['runtime_seconds']:.1f}s")
        print(f"report: {Path(args.output_dir)/'research_report.md'}")
        return 0
    rows=[]
    for run in args.runs:
        p=Path(run); metrics=json.loads((p/"metrics.json").read_text())
        for name,vals in metrics.items():
            rows.append((p.name,name,vals))
    lines=["# Synthetic run comparison","","Synthetic-only metrics; run configurations and split definitions remain in each run directory.",
           "","| Run | Model | MAE | RMSE | R² | F1 | AUPRC | FAR |","|---|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(x): return "—" if x is None else f"{float(x):.3f}"
    for run,name,m in rows:
        lines.append(f"| {run} | {name} | {fmt(m.get('mae'))} | {fmt(m.get('rmse'))} | {fmt(m.get('r2'))} | {fmt(m.get('f1'))} | {fmt(m.get('auprc'))} | {fmt(m.get('false_alarm_rate'))} |")
    Path(args.output).write_text("\n".join(lines)+"\n")
    print(f"comparison written to {args.output}")
    return 0
