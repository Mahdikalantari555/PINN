"""Validated lightweight writers for daily states and per-token contamination."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch


def write_model_outputs(out_dir,output,batch,*,run_manifest,validation_status):
    if not run_manifest or "run_kind" not in run_manifest: raise ValueError("run manifest required")
    if validation_status not in {"synthetic_only","unvalidated_real","owner_approved"}:
        raise ValueError("explicit validation status required")
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"posterior_daily.npz",states=output.states.detach().cpu().numpy(),
        event_probability=output.event_prob.detach().cpu().numpy(),day_index=np.arange(output.states.shape[1]))
    np.savez_compressed(out/"token_contamination.npz",probability=output.contamination_prob.detach().cpu().numpy(),
        token_mask=np.asarray(batch.token_mask,bool),day_index=np.asarray(batch.day_index))
    meta={"run_kind":run_manifest["run_kind"],"validation_status":validation_status,
          "claim_boundary":run_manifest.get("claim_boundary"),"outputs":["posterior_daily.npz","token_contamination.npz"]}
    (out/"output_manifest.json").write_text(json.dumps(meta,indent=2))
    return meta
