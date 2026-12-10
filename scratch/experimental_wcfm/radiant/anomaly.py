"""Split-conformal anomaly calibration; scores are anomalies, never stress labels."""
from __future__ import annotations
import numpy as np


def conformal_calibrate(calibration_scores,alpha=.05):
    x=np.asarray(calibration_scores,float); x=x[np.isfinite(x)]
    if not 0<alpha<1: raise ValueError("alpha must be in (0,1)")
    if len(x)<20: raise ValueError("at least 20 independent calibration scores are required")
    # Finite-sample upper-tail order statistic, conservative under exchangeability.
    rank=min(len(x),int(np.ceil((len(x)+1)*(1-alpha))))
    threshold=float(np.partition(x,rank-1)[rank-1])
    return {"alpha":float(alpha),"threshold":threshold,"n_calibration":int(len(x)),
            "method":"split-conformal upper-tail order statistic","claim":"anomaly only; not stress diagnosis"}


def conformal_alert(scores,calibration):
    x=np.asarray(scores,float); threshold=float(calibration["threshold"])
    return np.isfinite(x)&(x>threshold)


def fdr_summary(alerts,independent_null_mask):
    a=np.asarray(alerts,bool); null=np.asarray(independent_null_mask,bool)
    if a.shape!=null.shape: raise ValueError("alert/null mask shape mismatch")
    n=int(null.sum()); false=int((a&null).sum())
    return {"false_alerts":false,"null_count":n,"false_alert_rate":false/n if n else None,
            "claim":"requires independent null/test labels; not computed from unlabeled imagery"}
