"""Irregular acquisition token contract and fail-closed validation."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping
import numpy as np

FORBIDDEN_INPUT_FRAGMENTS=("metric","etric","eta_daily","etadaily")

@dataclass
class TokenBatch:
    """Batched acquisitions and daily forcing. Shapes: B,N,... and B,D,... .

    reflectance is scaled surface reflectance; BT is intentionally not accepted
    as a required field. S1 and thermal are optional branches with own masks.
    """
    reflectance: Any             # [B,N,K]
    sensor_id: Any               # [B,N], integer (0=L30, 1=S30, 2=S1)
    day_index: Any               # [B,N], integer daily indices
    qa: Any                      # [B,N,Q], fmask bits/proxy quality features
    reflectance_mask: Any        # [B,N,K] bool, per-band validity
    token_mask: Any              # [B,N] bool; nodata tokens false; cloud tokens true
    weather: Any                 # [B,D,7]: Rs,Tmin,Tmax,Tmean,P,ET0,u2
    weather_mask: Any            # [B,D,7] bool
    weather_units: Mapping[str,str]
    platform_id: Any | None = None  # [B,N], 0=L8,1=L9,2=S2A,3=S2B,4=S2C
    pixel_id: Any | None = None
    scene_id: Any | None = None
    s1_vv_vh: Any | None = None
    s1_mask: Any | None = None
    incidence_deg: Any | None = None
    thermal_toa_bt_k: Any | None = None
    thermal_mask: Any | None = None
    sun_zenith_deg: Any | None = None
    view_zenith_deg: Any | None = None
    relative_azimuth_deg: Any | None = None
    metadata: Mapping[str,Any] | None = None
    weather_issue_day: Any | None = None  # [B,D], issue day for each valid-time forcing value
    group_id: Any | None = None           # [B], stable farm/block group for leakage-safe evaluation


def validate_token_batch(batch: TokenBatch, *, require_s1=False, require_incidence=False):
    def arr(x): return np.asarray(x)
    x=arr(batch.reflectance); sid=arr(batch.sensor_id); day=arr(batch.day_index)
    qa=arr(batch.qa); mask=arr(batch.token_mask).astype(bool); bmask=arr(batch.reflectance_mask).astype(bool)
    w=arr(batch.weather); wm=arr(batch.weather_mask).astype(bool)
    if x.ndim!=3 or sid.shape!=x.shape[:2] or day.shape!=x.shape[:2] or mask.shape!=x.shape[:2]:
        raise ValueError("token arrays must have compatible [batch, acquisition, feature] shapes")
    if qa.ndim!=3 or qa.shape[:2]!=x.shape[:2]: raise ValueError("QA must have shape [B,N,Q]")
    if batch.platform_id is not None:
        pid=arr(batch.platform_id)
        if pid.shape!=x.shape[:2]: raise ValueError("platform_id must have shape [B,N]")
        optical_tokens=mask & (sid!=2)
        if np.any(optical_tokens & ((pid<0)|(pid>4))): raise ValueError("unknown optical platform_id")
        if np.any(mask & (sid == 0) & ~np.isin(pid, (0, 1))):
            raise ValueError("L30 token platform_id must identify Landsat-8 or Landsat-9")
        if np.any(mask & (sid == 1) & ~np.isin(pid, (2, 3, 4))):
            raise ValueError("S30 token platform_id must identify Sentinel-2A/B/C")
    if not np.all(mask.any(axis=1)): raise ValueError("each pixel sequence needs at least one valid acquisition")
    if bmask.shape!=x.shape: raise ValueError("reflectance mask must match reflectance shape")
    if w.ndim!=3 or w.shape[0]!=x.shape[0] or w.shape[2]!=7:
        raise ValueError("daily weather must be [B,D,7]: Rs,Tmin,Tmax,P,ET0,u2 and temperatures")
    if wm.shape!=w.shape: raise ValueError("weather mask shape mismatch")
    if batch.weather_issue_day is not None and arr(batch.weather_issue_day).shape!=w.shape[:2]:
        raise ValueError("weather_issue_day must have shape [B,D]")
    if np.any(bmask & ~np.isfinite(x)): raise ValueError("valid reflectance band is non-finite")
    s1valid=np.zeros_like(mask) if batch.s1_mask is None else arr(batch.s1_mask).astype(bool)
    if s1valid.shape!=mask.shape: raise ValueError("S1 mask shape mismatch")
    has_obs=(bmask.sum(axis=-1)>0)|((sid==2)&s1valid)
    if np.any(mask & ~has_obs):
        raise ValueError("valid token has neither valid optical bands nor declared S1 data")
    if np.any(wm & ~np.isfinite(w)): raise ValueError("valid weather value is non-finite")
    if not np.all(wm): raise ValueError("daily process forcing must be complete; missing values are not imputed")
    expected_units={"Rs":"MJ m-2 d-1","Tmin":"degC","Tmax":"degC","Tmean":"degC","P":"mm d-1","ET0":"mm d-1","u2":"m s-1"}
    for key,unit in expected_units.items():
        if batch.weather_units.get(key)!=unit: raise ValueError(f"weather {key} must declare unit {unit!r}")
    if batch.metadata is not None and batch.metadata.get("reflectance_unit") not in (None,"1"):
        raise ValueError("reflectance must be scaled dimensionless surface reflectance")
    if batch.scene_id is not None:
        scenes=arr(batch.scene_id)
        if scenes.shape!=mask.shape or np.any(mask & (scenes=="")): raise ValueError("scene IDs must align with every valid token")
    if batch.pixel_id is not None and arr(batch.pixel_id).shape not in ((x.shape[0],),(x.shape[0],1)):
        raise ValueError("pixel IDs must provide one stable ID per sequence")
    if batch.group_id is not None:
        groups=arr(batch.group_id).astype(str).reshape(-1)
        if groups.shape!=(x.shape[0],) or np.any(groups==""):
            raise ValueError("group_id must provide one non-empty stable group ID per sequence")
    if np.any((sid[mask]<0)|(sid[mask]>2)): raise ValueError("unknown sensor id")
    if np.any(day[mask]<0) or np.any(day[mask]>=w.shape[1]): raise ValueError("acquisition day outside weather grid")
    if np.any(mask & (sid==2)) and batch.s1_vv_vh is None:
        raise ValueError("S1 token declared without VV/VH values")
    if require_s1 and (batch.s1_vv_vh is None or batch.s1_mask is None): raise ValueError("S1 is required by config but absent")
    if batch.s1_vv_vh is not None:
        s1=arr(batch.s1_vv_vh)
        if s1.shape[:2]!=x.shape[:2] or s1.shape[-1]!=2: raise ValueError("S1 values must be [B,N,2]")
        if batch.s1_mask is None or arr(batch.s1_mask).shape!=x.shape[:2]: raise ValueError("S1 mask shape mismatch")
        sm=arr(batch.s1_mask).astype(bool)
        if np.any(sm & ~np.isfinite(s1).all(axis=-1)): raise ValueError("valid S1 observation is non-finite")
    if require_incidence and batch.incidence_deg is None: raise ValueError("incidence angle required for WCM")
    if batch.incidence_deg is not None:
        a=arr(batch.incidence_deg)
        if a.shape!=mask.shape: raise ValueError("incidence angle shape mismatch")
        if not np.isfinite(a).all() or np.any((a<=0)|(a>=90)): raise ValueError("incidence must be finite in (0,90) degrees")
    if batch.thermal_toa_bt_k is not None:
        if batch.thermal_mask is None: raise ValueError("thermal data requires an explicit mask")
        # Explicitly do not alias this channel to LST.
        if "lwir11_is_lst" in (batch.metadata or {}) and batch.metadata["lwir11_is_lst"]:
            raise ValueError("lwir11 is TOA BT, not LST")
    names=list(batch.weather_units)+(list((batch.metadata or {}).get("column_names",[])))
    for name in names:
        if any(f in str(name).lower() for f in FORBIDDEN_INPUT_FRAGMENTS):
            raise ValueError(f"forbidden derived-target input {name!r}")
    return batch


def validate_source_columns(columns):
    forbidden=[c for c in columns if any(f in str(c).lower() for f in FORBIDDEN_INPUT_FRAGMENTS)]
    if forbidden: raise ValueError(f"forbidden METRIC/ETaDaily column(s): {forbidden}")
