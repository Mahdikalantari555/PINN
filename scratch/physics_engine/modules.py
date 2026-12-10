"""Initial composable, unit-aware process kernels (NumPy and differentiable Torch)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .contracts import Quantity


def _torch_mode(*values) -> bool:
    return any(v.__class__.__module__.startswith("torch") for v in values)


def _valid(*quantities):
    if _torch_mode(*(q.values for q in quantities)):
        import torch
        out = quantities[0].valid
        for q in quantities[1:]:
            out = out & q.valid
        return out
    return np.logical_and.reduce([q.valid for q in quantities])


def _check_unit(inputs: Mapping[str, Quantity], name: str, unit: str) -> Quantity:
    if name not in inputs:
        raise KeyError(f"missing required input {name!r}")
    q = inputs[name]
    if q.unit != unit:
        raise ValueError(f"{name} requires unit {unit!r}, got {q.unit!r}")
    return q


class ProcessModule:
    """Base contract; modules are pure transformations and own no training state."""
    name: str
    requires: Mapping[str, str]
    provides: Mapping[str, str]

    def evaluate(self, inputs: Mapping[str, Quantity]) -> Mapping[str, Quantity]:
        raise NotImplementedError


@dataclass(frozen=True)
class PARFromRs(ProcessModule):
    par_fraction: float = 0.48
    name: str = "par_from_rs"
    requires = {"Rs": "MJ m-2 d-1"}
    provides = {"PAR": "MJ m-2 d-1"}

    def __post_init__(self):
        if not 0 < self.par_fraction <= 1:
            raise ValueError("par_fraction must be in (0, 1]")

    def evaluate(self, inputs):
        rs = _check_unit(inputs, "Rs", "MJ m-2 d-1")
        if _torch_mode(rs.values):
            import torch
            if bool(torch.any(rs.valid & (rs.values < 0)).item()): raise ValueError("Rs must be non-negative")
        elif np.any(rs.valid & (rs.values < 0)):
            raise ValueError("Rs must be non-negative")
        return {"PAR": Quantity(rs.values * self.par_fraction, "MJ m-2 d-1", rs.valid,
                                 None if rs.uncertainty is None else rs.uncertainty * self.par_fraction)}


@dataclass(frozen=True)
class FAPARFromLAI(ProcessModule):
    extinction_k: float = 0.38
    name: str = "fapar_from_lai"
    requires = {"LAI": "m2 m-2"}
    provides = {"fAPAR": "1"}

    def __post_init__(self):
        if self.extinction_k <= 0: raise ValueError("extinction_k must be positive")

    def evaluate(self, inputs):
        lai = _check_unit(inputs, "LAI", "m2 m-2")
        if _torch_mode(lai.values):
            import torch
            if bool(torch.any(lai.valid & (lai.values < 0)).item()): raise ValueError("LAI must be non-negative")
            out = 1 - torch.exp(-self.extinction_k * lai.values)
        else:
            if np.any(lai.valid & (lai.values < 0)): raise ValueError("LAI must be non-negative")
            out = 1 - np.exp(-self.extinction_k * lai.values)
        return {"fAPAR": Quantity(out, "1", lai.valid)}


@dataclass(frozen=True)
class APARFromPARFAPAR(ProcessModule):
    name: str = "apar_from_par_fapar"
    requires = {"PAR": "MJ m-2 d-1", "fAPAR": "1"}
    provides = {"APAR": "MJ m-2 d-1"}

    def evaluate(self, inputs):
        par = _check_unit(inputs, "PAR", "MJ m-2 d-1")
        fapar = _check_unit(inputs, "fAPAR", "1")
        if par.shape != fapar.shape: raise ValueError("PAR and fAPAR shapes must match")
        if _torch_mode(par.values, fapar.values):
            import torch
            if bool(torch.any(par.valid & (par.values < 0)).item()): raise ValueError("PAR must be non-negative")
            if bool(torch.any(fapar.valid & ((fapar.values < 0) | (fapar.values > 1))).item()):
                raise ValueError("fAPAR must be in [0, 1]")
        else:
            if np.any(par.valid & (par.values < 0)): raise ValueError("PAR must be non-negative")
            if np.any(fapar.valid & ((fapar.values < 0) | (fapar.values > 1))):
                raise ValueError("fAPAR must be in [0, 1]")
        return {"APAR": Quantity(par.values * fapar.values, "MJ m-2 d-1", _valid(par, fapar))}


@dataclass(frozen=True)
class TemperatureResponse(ProcessModule):
    tbase_c: float = 9.0
    topt_c: float = 32.0
    tmax_c: float = 45.0
    name: str = "temperature_response"
    requires = {"Tmean": "degC"}
    provides = {"fT": "1"}

    def __post_init__(self):
        if not self.tbase_c < self.topt_c < self.tmax_c:
            raise ValueError("require tbase < topt < tmax")

    def evaluate(self, inputs):
        t = _check_unit(inputs, "Tmean", "degC")
        if _torch_mode(t.values):
            import torch
            v=t.values
            rising=((v-self.tbase_c)/(self.topt_c-self.tbase_c)).clamp(0,1)
            falling=((self.tmax_c-v)/(self.tmax_c-self.topt_c)).clamp(0,1)
            out=torch.where(v < self.topt_c, rising, falling)
            out=torch.where((v <= self.tbase_c)|(v >= self.tmax_c), torch.zeros_like(out), out)
        else:
            v=np.asarray(t.values)
            out=np.where(v < self.topt_c,
                         np.clip((v-self.tbase_c)/(self.topt_c-self.tbase_c),0,1),
                         np.clip((self.tmax_c-v)/(self.tmax_c-self.topt_c),0,1))
            out=np.where((v <= self.tbase_c)|(v >= self.tmax_c),0.0,out)
        return {"fT": Quantity(out, "1", t.valid)}


@dataclass(frozen=True)
class VPDFromTemperatureRH(ProcessModule):
    name: str = "vpd_from_temperature_rh"
    requires = {"Tmean": "degC", "RH": "%"}
    provides = {"VPD": "kPa"}

    def evaluate(self, inputs):
        t=_check_unit(inputs,"Tmean","degC"); rh=_check_unit(inputs,"RH","%")
        if t.shape != rh.shape: raise ValueError("Tmean and RH shapes must match")
        if _torch_mode(t.values,rh.values):
            import torch
            if bool(torch.any(t.valid & (torch.abs(t.values)>80)).item()): raise ValueError("Tmean outside plausible range [-80,80] degC")
            if bool(torch.any(rh.valid & ((rh.values<0)|(rh.values>100))).item()): raise ValueError("RH must be in [0,100]")
            es=0.6108*torch.exp(17.27*t.values/(t.values+237.3))
            out=es*(1-rh.values/100)
        else:
            if np.any(t.valid & (np.abs(t.values)>80)): raise ValueError("Tmean outside plausible range [-80,80] degC")
            if np.any(rh.valid & ((rh.values<0)|(rh.values>100))): raise ValueError("RH must be in [0,100]")
            es=0.6108*np.exp(17.27*t.values/(t.values+237.3))
            out=es*(1-rh.values/100)
        return {"VPD": Quantity(out,"kPa",_valid(t,rh))}


@dataclass(frozen=True)
class VPDLimitation(ProcessModule):
    critical_vpd_kpa: float = 4.0
    name: str = "vpd_limitation"
    requires = {"VPD": "kPa"}
    provides = {"fVPD": "1"}

    def __post_init__(self):
        if self.critical_vpd_kpa <= 0: raise ValueError("critical_vpd_kpa must be positive")

    def evaluate(self, inputs):
        q=_check_unit(inputs,"VPD","kPa")
        if _torch_mode(q.values):
            import torch
            if bool(torch.any(q.valid & (q.values<0)).item()): raise ValueError("VPD must be non-negative")
            out=(1-q.values/self.critical_vpd_kpa).clamp(0,1)
        else:
            if np.any(q.valid & (q.values<0)): raise ValueError("VPD must be non-negative")
            out=np.clip(1-q.values/self.critical_vpd_kpa,0,1)
        return {"fVPD": Quantity(out,"1",q.valid)}


@dataclass(frozen=True)
class RUEGrowth(ProcessModule):
    rue_g_mj: float = 1.8
    name: str = "rue_growth"
    requires = {"APAR": "MJ m-2 d-1", "fT": "1", "fW": "1", "fVPD": "1"}
    provides = {"dBiomass": "g DM m-2 d-1"}

    def __post_init__(self):
        if self.rue_g_mj <= 0: raise ValueError("RUE must be positive")

    def evaluate(self, inputs):
        apar=_check_unit(inputs,"APAR","MJ m-2 d-1")
        ft=_check_unit(inputs,"fT","1"); fw=_check_unit(inputs,"fW","1"); fv=_check_unit(inputs,"fVPD","1")
        if any(q.shape != apar.shape for q in (ft,fw,fv)): raise ValueError("growth inputs must have matching shapes")
        if _torch_mode(apar.values,ft.values,fw.values,fv.values):
            import torch
            if bool(torch.any(apar.valid & (apar.values < 0)).item()): raise ValueError("APAR must be non-negative")
            factors=(ft.values,fw.values,fv.values)
            if any(bool(torch.any(q.valid & ((v<0)|(v>1))).item()) for q,v in zip((ft,fw,fv),factors)):
                raise ValueError("limitation factors must be in [0,1]")
            out=self.rue_g_mj*apar.values*ft.values*fw.values*fv.values
        else:
            if np.any(apar.valid & (apar.values < 0)): raise ValueError("APAR must be non-negative")
            if any(np.any(q.valid & ((v<0)|(v>1))) for q,v in zip((ft,fw,fv),(ft.values,fw.values,fv.values))):
                raise ValueError("limitation factors must be in [0,1]")
            out=self.rue_g_mj*apar.values*ft.values*fw.values*fv.values
        return {"dBiomass": Quantity(out,"g DM m-2 d-1",_valid(apar,ft,fw,fv))}


@dataclass(frozen=True)
class KcSaviET(ProcessModule):
    """Empirical ET0×Kc(SAVI) observation prior; not an energy-balance model."""
    slope_per_savi: float
    intercept: float
    offset_mm_d: float = 0.0
    kc_bounds: tuple[float,float] = (0.1,1.3)
    name: str = "kc_savi_et"
    requires = {"ET0": "mm d-1", "SAVI": "1"}
    provides = {"ETa_prior": "mm d-1"}

    def __post_init__(self):
        lo,hi=self.kc_bounds
        if not 0 <= lo < hi: raise ValueError("Kc bounds must satisfy 0 <= low < high")

    def evaluate(self, inputs):
        et0=_check_unit(inputs,"ET0","mm d-1"); savi=_check_unit(inputs,"SAVI","1")
        if et0.shape != savi.shape: raise ValueError("ET0 and SAVI shapes must match")
        if _torch_mode(et0.values,savi.values):
            import torch
            if bool(torch.any(et0.valid & (et0.values<0)).item()): raise ValueError("ET0 must be non-negative")
            kc=(self.intercept+self.slope_per_savi*savi.values).clamp(*self.kc_bounds)
            et=et0.values*kc+self.offset_mm_d
            et=et.clamp_min(0)
        else:
            if np.any(et0.valid & (et0.values<0)): raise ValueError("ET0 must be non-negative")
            kc=np.clip(self.intercept+self.slope_per_savi*savi.values,*self.kc_bounds)
            et=np.maximum(et0.values*kc+self.offset_mm_d,0)
        return {"ETa_prior": Quantity(et,"mm d-1",_valid(et0,savi))}
