"""Reference PROSAIL integration, differentiable emulator, WCM wrappers, robust likelihood."""
from __future__ import annotations
from dataclasses import dataclass
import csv
import numpy as np
import torch
from torch import nn

@dataclass(frozen=True)
class SpectralResponse:
    wavelengths_nm: np.ndarray
    band_names: tuple[str,...]
    response: np.ndarray
    source: str
    def __post_init__(self):
        wl=np.asarray(self.wavelengths_nm,float); r=np.asarray(self.response,float)
        if wl.ndim!=1 or wl.size<2 or np.any(np.diff(wl)<=0): raise ValueError("wavelengths must be increasing 1-D")
        if r.ndim!=2 or r.shape!=(len(self.band_names),wl.size): raise ValueError("SRF shape must be [bands,wavelengths]")
        if not np.isfinite(r).all() or np.any(r<0) or np.any(r.sum(axis=1)<=0): raise ValueError("invalid SRF response")
        if not self.source: raise ValueError("SRF source/provenance required")
        object.__setattr__(self,"wavelengths_nm",wl); object.__setattr__(self,"response",r/r.sum(axis=1,keepdims=True))
    def select_bands(self, band_names):
        """Return a strict ordered subset; missing/duplicate bands are errors."""
        names = tuple(str(name) for name in band_names)
        if not names or len(set(names)) != len(names):
            raise ValueError("selected SRF bands must be non-empty and unique")
        lookup = {name: i for i, name in enumerate(self.band_names)}
        missing = [name for name in names if name not in lookup]
        if missing:
            raise ValueError(f"SRF is missing required shared HLS band(s): {missing}")
        indices = [lookup[name] for name in names]
        return SpectralResponse(self.wavelengths_nm, names, self.response[indices],
                                f"{self.source}; selected={','.join(names)}")

    @classmethod
    def from_npz(cls,path):
        z=np.load(path,allow_pickle=False)
        return cls(z["wavelengths_nm"],tuple(z["band_names"].astype(str)),z["response"],str(z["source"].item()))

    @classmethod
    def from_csv(cls,path,*,source,wavelength_column="wavelength_nm"):
        """Load a wide CSV: one wavelength column and one response column per band."""
        with open(path,"r",encoding="utf-8-sig",newline="") as stream:
            reader=csv.DictReader(stream)
            if not reader.fieldnames or wavelength_column not in reader.fieldnames:
                raise ValueError(f"CSV must contain wavelength column {wavelength_column!r}")
            bands=tuple(name for name in reader.fieldnames if name!=wavelength_column)
            if not bands: raise ValueError("CSV must contain at least one band response column")
            wavelengths=[]; rows=[]
            for row in reader:
                wavelengths.append(float(row[wavelength_column]))
                rows.append([float(row[name]) for name in bands])
        if not rows: raise ValueError("SRF CSV contains no samples")
        response=np.asarray(rows,dtype=float).T
        return cls(np.asarray(wavelengths,dtype=float),bands,response,source)


SOIL_MOISTURE_MIX=0.5  # psoil: dry/wet soil spectrum blend held at mid-mix


def prosail_reference(features,srf:SpectralResponse):
    """CPU PROSAIL oracle integrated with supplied sensor SRFs; not differentiable.

    The last feature column is the PROSAIL soil **brightness factor** ``rsoil``,
    not a reflectance. PROSAIL's ``rsoil0`` argument expects the full 2101-sample
    soil spectrum; passing a scalar there (the previous behaviour) produced a flat
    grey soil of that reflectance at every wavelength, which is not a soil and
    drove NIR reflectance above 1. The soil spectrum is now the standard
    brightness x dry/wet mixture, with ``psoil`` fixed at ``SOIL_MOISTURE_MIX``.
    """
    try: import prosail
    except ImportError as exc: raise RuntimeError("install optional prosail package to use reference oracle") from exc
    x=np.asarray(features,dtype=float)
    if x.ndim!=2 or x.shape[1]!=15 or not np.isfinite(x).all(): raise ValueError("PROSAIL features must be finite [N,15]")
    if srf.wavelengths_nm[0]<400 or srf.wavelengths_nm[-1]>2500: raise ValueError("SRF outside PROSAIL 400-2500 nm grid")
    spec=[]
    for row in x:
        n,cab,car,cbrown,cw,cm,lai,lidfa,hspot,tts,tto,psi,ant,alpha,soil_brightness=row
        if soil_brightness<=0: raise ValueError("soil brightness factor must be positive")
        y=prosail.run_prosail(n,cab,car,cbrown,cw,cm,lai,lidfa,hspot,tts,tto,psi,
            ant=ant,alpha=alpha,prospect_version="5",factor="SDR",
            rsoil=float(soil_brightness),psoil=SOIL_MOISTURE_MIX)
        sampled=np.interp(srf.wavelengths_nm,np.arange(400.,2501.),y)
        integrate=getattr(np,"trapezoid",None)
        if integrate is None: integrate=np.trapz
        numerator=integrate(srf.response*sampled[None,:],x=srf.wavelengths_nm,axis=1)
        denominator=integrate(srf.response,x=srf.wavelengths_nm,axis=1)
        spec.append(numerator/denominator)
    return np.asarray(spec,dtype=np.float32)


class OpticalEmulator(nn.Module):
    """Compact differentiable approximation to PROSAIL+SRF reflectance.

    Inputs are standardized with per-feature buffers (identity until
    ``train_optical_emulator`` fits them on the training split): the PROSAIL
    design domain spans ~4 orders of magnitude across columns (``cw`` ~0.002-0.05
    vs ``cab`` 5-80), and without standardization an MLP cannot fit the NIR/SWIR
    response to the R0 gate tolerance. Standardization is part of the emulator,
    so callers keep feeding raw PROSAIL features.
    """
    def __init__(self,n_bands,hidden=256,n_features=15,depth=3):
        super().__init__(); self.n_bands=int(n_bands); self.n_features=int(n_features)
        self.register_buffer("input_mean",torch.zeros(int(n_features)))
        self.register_buffer("input_std",torch.ones(int(n_features)))
        layers=[nn.Linear(n_features,int(hidden)),nn.SiLU()]
        for _ in range(int(depth)-1):
            layers+=[nn.Linear(int(hidden),int(hidden)),nn.SiLU()]
        layers+=[nn.Linear(int(hidden),n_bands),nn.Sigmoid()]
        self.net=nn.Sequential(*layers)
        self.radiant_gate_passed=False; self.radiant_rmse_gate_passed=False
    def forward(self,features):
        if features.shape[-1]!=self.n_features: raise ValueError("optical emulator feature dimension mismatch")
        return self.net((features-self.input_mean)/self.input_std)


def sample_prosail_features(n,seed=0):
    """Bounded emulator-design draws; not locally calibrated physiological priors.

    The last column is the PROSAIL soil **brightness factor** ``rsoil``
    (dimensionless, 1.0 = the standard PROSAIL soil spectrum), bounded to the
    range used in PROSAIL retrievals. It is not a reflectance: PROSAIL builds the
    soil spectrum as ``rsoil * (psoil*rsoil1 + (1-psoil)*rsoil2)`` and this module
    fixes ``psoil`` at 0.5 (see ``SOIL_MOISTURE_MIX``). With this
    parameterization the integrated reflectance stays below 1 across the design
    domain (max 0.687 over 6 000 random draws spanning every bound); the previous
    scalar-``rsoil0`` form behaved as a flat grey soil and produced NIR > 1.
    See Research/physics_registry/radiant_hls_observation_v1.md.
    """
    rng=np.random.default_rng(seed); ranges=np.array([[1.,2.],[5,80],[2,20],[0,1],[.002,.05],[.003,.03],
        [0,8],[20,70],[.01,.5],[0,70],[0,15],[0,180],[0,20],[30,60],[.5,2.]],float)
    n=int(n)
    if n<1: raise ValueError("n must be positive")
    # Independent Latin-hypercube strata reduce blind spots in the 15-D
    # PROSAIL parameter domain without reusing samples across data splits.
    unit=np.empty((n,len(ranges)),dtype=np.float64)
    for j in range(len(ranges)):
        unit[:,j]=(rng.permutation(n)+rng.random(n))/n
    return (ranges[:,0]+unit*(ranges[:,1]-ranges[:,0])).astype(np.float32)


def train_optical_emulator(x_train,y_train,x_val,y_val,x_test,y_test,*,epochs=100,batch_size=1024,seed=0,patience=12):
    """Fit/early-stop on train/validation; evaluate the gate on a disjoint >=100k test set."""
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(1)
    xtr=torch.as_tensor(x_train,dtype=torch.float32); ytr=torch.as_tensor(y_train,dtype=torch.float32)
    xv=torch.as_tensor(x_val,dtype=torch.float32); yv=torch.as_tensor(y_val,dtype=torch.float32)
    xt=torch.as_tensor(x_test,dtype=torch.float32); yt=torch.as_tensor(y_test,dtype=torch.float32)
    if any(z.ndim!=2 for z in (xtr,ytr,xv,yv,xt,yt)) or xtr.shape[1]!=15 or xv.shape[1]!=15 or xt.shape[1]!=15 or ytr.shape[1]!=yv.shape[1] or yt.shape[1]!=ytr.shape[1]:
        raise ValueError("emulator data shape mismatch")
    if len(xtr)==0 or len(xv)==0 or len(xt)==0: raise ValueError("train, validation, and test must be disjoint non-empty arrays")
    if any(not torch.isfinite(z).all() for z in (xtr,ytr,xv,yv,xt,yt)):
        raise ValueError("emulator splits must contain only finite values")
    if any(torch.any((z<0)|(z>1)) for z in (ytr,yv,yt)):
        raise ValueError("oracle reflectance targets must be in [0,1]")
    # Fail closed on exact feature-row overlap: validation/test leakage can
    # otherwise make the 100k oracle gate look much better than it is.
    def row_keys(z):
        return {np.ascontiguousarray(row).tobytes() for row in z.detach().cpu().numpy()}
    tr_keys=row_keys(xtr); val_keys=row_keys(xv); test_keys=row_keys(xt)
    if tr_keys & val_keys or tr_keys & test_keys or val_keys & test_keys:
        raise ValueError("train, validation, and test feature rows must be disjoint")
    model=OpticalEmulator(ytr.shape[1])
    # Fit input standardization on the training split only (never on val/test).
    with torch.no_grad():
        model.input_mean.copy_(xtr.mean(dim=0)); model.input_std.copy_(xtr.std(dim=0).clamp_min(1e-6))
    opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(int(epochs),1))
    best=float("inf"); state=None; best_ep=0; stale=0; rng=np.random.default_rng(seed)
    for epoch in range(int(epochs)):
        model.train(); order=rng.permutation(len(xtr))
        for start in range(0,len(xtr),batch_size):
            ix=order[start:start+batch_size]; pred=model(xtr[ix])
            loss=torch.nn.functional.huber_loss(pred,ytr[ix],delta=.02)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad(): mae=float(torch.mean(torch.abs(model(xv)-yv)))
        if mae<best:
            best=mae; best_ep=epoch+1; stale=0; state={k:v.clone() for k,v in model.state_dict().items()}
        else: stale+=1
        if stale>=patience: break
    if state is not None: model.load_state_dict(state)
    with torch.no_grad(): band_rmse=torch.sqrt(torch.mean((model(xt)-yt)**2,dim=0)); rmse=float(torch.sqrt(torch.mean((model(xt)-yt)**2)))
    rmse_gate=bool(len(xt)>=100_000 and torch.all(band_rmse<=.01))
    model.radiant_rmse_gate_passed=rmse_gate; model.radiant_gate_passed=False
    report={"epochs":best_ep,"validation_mae":best,"validation_rmse":rmse,
            "rmse_by_band":band_rmse.detach().tolist(),"parameter_count":sum(p.numel() for p in model.parameters()),
            "passed_rmse_gate":rmse_gate,"oracle_test_samples":int(len(xt)),
            "gradient_gate_passed":False,"radiant_gate_passed":False}
    return model,report


def authorize_emulator_gates(model,rmse_report,gradient_report):
    """Unlock the optical loss only after both SPEC R-OPT criteria pass."""
    rmse_ok=bool(rmse_report.get("passed_rmse_gate",False))
    grad_ok=bool(gradient_report.get("passed",False) and gradient_report.get("gradient_correlation",-np.inf)>=.95)
    model.radiant_rmse_gate_passed=rmse_ok; model.radiant_gradient_gate_passed=grad_ok
    model.radiant_gate_passed=rmse_ok and grad_ok
    return model.radiant_gate_passed


def finite_difference_gradient_correlation(
    model, x, oracle_fn, *, n_samples=16, step=1e-3, seed=0,
    min_reference_magnitude=1e-3,
):
    """Compare emulator gradients with central-FD PROSAIL gradients.

    Correlation and relative MAE use every finite, numerically nonzero entry.
    Sign agreement is evaluated only where the reference derivative magnitude
    reaches the owner-approved 1e-3 threshold, preventing finite-difference
    noise and structurally-zero PROSPECT parameters from dominating the sign
    statistic. Exclusions are reported explicitly; no gate threshold is relaxed.
    """
    if not np.isfinite(min_reference_magnitude) or min_reference_magnitude <= 0:
        raise ValueError("min_reference_magnitude must be finite and positive")
    rng=np.random.default_rng(seed); xa=np.asarray(x,dtype=np.float32)
    if xa.ndim!=2 or xa.shape[1]!=15 or len(xa)<2: raise ValueError("gradient fixture must be [N>=2,15]")
    base=xa[rng.choice(len(xa),size=min(n_samples,len(xa)),replace=False)]
    xt=torch.tensor(base,dtype=torch.float32,requires_grad=True); pred=model(xt); grads=[]
    for band in range(pred.shape[-1]):
        g=torch.autograd.grad(pred[:,band].sum(),xt,retain_graph=True)[0]; grads.append(g.detach().numpy())
    grad_model=np.stack(grads,axis=-1); grad_ref=np.empty_like(grad_model)
    for j in range(xa.shape[1]):
        xp=base.copy(); xm=base.copy(); xp[:,j]+=step; xm[:,j]-=step
        grad_ref[:,j,:]=(np.asarray(oracle_fn(xp))-np.asarray(oracle_fn(xm)))/(2*step)
    a=grad_model.ravel(); b=grad_ref.ravel()
    finite=np.isfinite(a)&np.isfinite(b)&((np.abs(a)+np.abs(b))>1e-10)
    corr=float(np.corrcoef(a[finite],b[finite])[0,1]) if finite.sum()>2 and np.std(a[finite])>0 and np.std(b[finite])>0 else float("nan")
    mae=float(np.mean(np.abs(a[finite]-b[finite]))) if finite.any() else float("inf")
    ref_rms=float(np.sqrt(np.mean(b[finite]**2))) if finite.any() else 0.0
    relative_mae=mae/max(ref_rms,1e-12)
    sign_eligible=finite&(np.abs(b)>=float(min_reference_magnitude))
    sign_agreement=float(np.mean(np.sign(a[sign_eligible])==np.sign(b[sign_eligible]))) if sign_eligible.any() else 0.0
    excluded=int(finite.sum()-sign_eligible.sum())
    passed=bool(np.isfinite(corr) and corr>=.95 and sign_eligible.any()
                 and sign_agreement>=.95 and relative_mae<=.20)
    return {
        "gradient_correlation":corr,"gradient_mae":mae,"gradient_relative_mae":relative_mae,
        "sign_agreement":sign_agreement,"finite_entries":int(finite.sum()),
        "sign_eligible_entries":int(sign_eligible.sum()),
        "sign_excluded_entries":excluded,
        "sign_excluded_fraction":float(excluded/finite.sum()) if finite.any() else 1.0,
        "sign_reference_magnitude_threshold":float(min_reference_magnitude),
        "passed":passed,
    }


def robust_student_t_nll(residual,scale,df=4.0):
    if df<=2 or not torch.isfinite(torch.as_tensor(df)): raise ValueError("Student-t df must exceed 2")
    scale=scale.clamp_min(1e-5); z=residual/scale
    df_t=torch.as_tensor(df,device=z.device,dtype=z.dtype)
    c=torch.lgamma((df_t+1)/2)-torch.lgamma(df_t/2)-.5*torch.log(df_t*torch.pi)-torch.log(scale)
    return -(c-((df_t+1)/2)*torch.log1p(z.square()/df_t))


def mix_contamination(clean,cloud_spectrum,cloud_prob,shadow_prob,dust_amplitude=None):
    c=cloud_prob.clamp(0,1).unsqueeze(-1); s=shadow_prob.clamp(0,1).unsqueeze(-1)
    dust=0 if dust_amplitude is None else dust_amplitude.unsqueeze(-1)
    clear=(1-s)*clean+s*(.2*clean)
    return ((1-c)*clear+c*cloud_spectrum+dust).clamp(0,1)


PLATFORM_DECODER_KEYS = {
    0: "L8_OLI", 1: "L9_OLI", 2: "S2A_MSI", 3: "S2B_MSI", 4: "S2C_MSI",
}
PLATFORM_SRF_BANDS = {
    "L8_OLI": ("blue", "green", "red", "nir08", "swir16", "swir22"),
    "L9_OLI": ("blue", "green", "red", "nir08", "swir16", "swir22"),
    "S2A_MSI": ("blue", "green", "red", "nir08a", "swir16", "swir22"),
    "S2B_MSI": ("blue", "green", "red", "nir08a", "swir16", "swir22"),
    "S2C_MSI": ("blue", "green", "red", "nir08a", "swir16", "swir22"),
}


def load_optical_decoder_bank(checkpoint_paths, *, map_location="cpu"):
    """Load only gate-passed, six-band, platform-matched R0 checkpoints."""
    bank = nn.ModuleDict()
    for sensor_key, checkpoint_path in checkpoint_paths.items():
        if sensor_key not in PLATFORM_SRF_BANDS:
            raise ValueError(f"unknown optical sensor key {sensor_key!r}")
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        expected_platform = next(pid for pid, key in PLATFORM_DECODER_KEYS.items()
                                 if key == sensor_key)
        if checkpoint.get("gate_passed") is not True:
            raise RuntimeError(f"{sensor_key}: checkpoint has no passing R0 gate")
        if checkpoint.get("sensor_key") != sensor_key or checkpoint.get("platform_id") != expected_platform:
            raise ValueError(f"{sensor_key}: checkpoint platform identity mismatch")
        if tuple(checkpoint.get("band_names", ())) != PLATFORM_SRF_BANDS[sensor_key]:
            raise ValueError(f"{sensor_key}: checkpoint shared-band order mismatch")
        if checkpoint.get("n_bands") != 6 or checkpoint.get("n_features") != 15:
            raise ValueError(f"{sensor_key}: checkpoint dimensions are incompatible")
        srf_hash = checkpoint.get("srf_sha256")
        if not isinstance(srf_hash, str) or len(srf_hash) != 64 or any(
            ch not in "0123456789abcdefABCDEF" for ch in srf_hash
        ):
            raise ValueError(f"{sensor_key}: checkpoint lacks a valid SRF SHA-256 provenance hash")
        decoder = OpticalEmulator(n_bands=6, hidden=int(checkpoint["hidden"]),
                                  n_features=15, depth=int(checkpoint["depth"]))
        decoder.load_state_dict(checkpoint["state_dict"], strict=True)
        # The R0 verdict belongs to these weights. A frozen decoder keeps that
        # verdict valid for every model built on it; fitting the observation
        # operator on real reflectance would silently retire the gate.
        decoder.requires_grad_(False)
        decoder.radiant_gate_passed = True
        decoder.platform_id = expected_platform
        decoder.sensor_key = sensor_key
        decoder.radiant_band_names = tuple(checkpoint["band_names"])
        bank[sensor_key] = decoder
    return bank
