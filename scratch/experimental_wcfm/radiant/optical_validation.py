"""End-to-end, provenance-tracked PROSAIL + sensor-SRF emulator validation."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .observations import (SpectralResponse, prosail_reference, sample_prosail_features,
                           train_optical_emulator, finite_difference_gradient_correlation,
                           authorize_emulator_gates)

def _oracle_in_chunks(features, srf, chunk_size):
    chunks=[]
    for start in range(0, len(features), chunk_size): chunks.append(prosail_reference(features[start:start+chunk_size], srf))
    return np.concatenate(chunks, axis=0)

def run_optical_validation(srf: SpectralResponse, *, n_train=30000, n_validation=5000,
                           n_test=100000, epochs=100, batch_size=1024,
                           oracle_chunk_size=256, gradient_samples=32, seed=2026, report_path=None):
    """Generate independent LHS splits, train, test and gradient-check the emulator.
    The test set is generated independently and never used for fitting or early stopping.
    The optical loss remains locked unless both gates pass.
    """
    if n_train < 1000 or n_validation < 200 or n_test < 100000:
        raise ValueError("R0 requires >=1000 train, >=200 validation and >=100000 independent test samples")
    if oracle_chunk_size < 1 or gradient_samples < 2: raise ValueError("oracle_chunk_size must be positive and gradient_samples >= 2")
    x_train=sample_prosail_features(n_train,seed=seed); x_val=sample_prosail_features(n_validation,seed=seed+1); x_test=sample_prosail_features(n_test,seed=seed+2)
    y_train=_oracle_in_chunks(x_train,srf,oracle_chunk_size); y_val=_oracle_in_chunks(x_val,srf,oracle_chunk_size); y_test=_oracle_in_chunks(x_test,srf,oracle_chunk_size)
    model,rmse_report=train_optical_emulator(x_train,y_train,x_val,y_val,x_test,y_test,epochs=epochs,batch_size=batch_size,seed=seed)
    oracle_fn=lambda x: prosail_reference(x,srf)
    gradient_report=finite_difference_gradient_correlation(model,x_test,oracle_fn,n_samples=gradient_samples,seed=seed+3)
    unlocked=authorize_emulator_gates(model,rmse_report,gradient_report)
    # The nested block was written before the gradient gate ran; its "not yet
    # evaluated" placeholders must not read as a failed gate in a passed report.
    rmse_report={**rmse_report,"gradient_gate_passed":bool(model.radiant_gradient_gate_passed),
                 "radiant_gate_passed":bool(unlocked)}
    report={"status":"R0_OPTICAL_GATES_PASSED" if unlocked else "R0_OPTICAL_GATES_BLOCKED",
            "srf_source":srf.source,"band_names":list(srf.band_names),
            "wavelength_range_nm":[float(srf.wavelengths_nm[0]),float(srf.wavelengths_nm[-1])],
            "split_sizes":{"train":int(n_train),"validation":int(n_validation),"test":int(n_test)},
            "rmse_gate":rmse_report,"gradient_gate":gradient_report,"radiant_gate_passed":bool(unlocked),
            "claim":"PROSAIL oracle plus supplied SRF emulator validation only; not field validation"}
    if report_path is not None:
        path=Path(report_path); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    return model,report
