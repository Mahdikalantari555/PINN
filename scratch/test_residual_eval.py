import sys
from pathlib import Path
import pandas as pd
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from residual_eval import make_masks

def test_no_overlap():
    df = pd.read_csv("/home/mahdi/RS/Thesis/PINN/scratch/results/local_run/timeseries/field_timeseries.csv")
    df["date"]=pd.to_datetime(df["date"])
    m = make_masks(df, seed=0)
    masked = set(zip(m.field, m.date.astype(str)))
    obs = set(zip(df.field, df.date.astype(str)))
    assert masked.issubset(obs)
    assert not m.duplicated(["field","date"]).any()

def test_masked_excluded_from_inputs():
    df = pd.read_csv("/home/mahdi/RS/Thesis/PINN/scratch/results/local_run/timeseries/field_timeseries.csv")
    df["date"]=pd.to_datetime(df["date"])
    m = make_masks(df, seed=0)
    masked = set(zip(m.field, m.date.astype(str)))
    inp = df[~df.apply(lambda r: (r.field, str(r.date)) in masked, axis=1)]
    for _, r in m.iterrows():
        sub = inp[(inp.field==r.field)&(inp.date.astype(str)==str(r.date))]
        assert len(sub)==0
