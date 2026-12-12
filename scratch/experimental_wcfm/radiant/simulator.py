"""Independent RADIANT twin for identifiability/software smoke only.

This generator uses its own saturating canopy and bucket equations and does not
import the candidate physics, optical emulator, model or loss code.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .data import TokenBatch
from .solar import solar_angles_noaa

@dataclass
class TwinData:
    batch:TokenBatch
    truth:dict[str,np.ndarray]
    seed:int
    claim:str="synthetic twin only; not real-data validation"


def generate_twin(n_pixels=64,n_days=180,seed=42,*,min_revisit=5,max_revisit=15,cloud_probability=.18):
    if n_pixels<2 or n_days<60 or not 1<=min_revisit<max_revisit: raise ValueError("invalid twin dimensions/cadence")
    rng=np.random.default_rng(seed); b=int(n_pixels); d=int(n_days)
    weather=np.zeros((b,d,7),np.float32); truth={k:np.zeros((b,d),np.float32) for k in
        ("biomass","soil_water","event","stress","fapar")}
    truth["rue_g_mj"]=np.zeros(b,np.float32)
    truth["biomass_capacity_g_m2"]=np.zeros(b,np.float32)
    truth["initial_soil_water"]=np.zeros(b,np.float32)
    truth["seasonal_multiplier"]=np.ones((b,d),np.float32)
    for i in range(b):
        phase=rng.uniform(-.3,.3)
        day=np.arange(d)
        # Fixed annual period: a six-year twin must contain six seasonal cycles,
        # not one stretched seasonal cycle over the entire simulation horizon.
        annual_phase=day/365.25+phase
        tmean=21+10*np.sin(2*np.pi*annual_phase)
        weather[i,:,0]=np.maximum(0,18+10*np.sin(2*np.pi*(annual_phase-.1)))
        weather[i,:,1]=tmean-7; weather[i,:,2]=tmean+7; weather[i,:,3]=tmean
        weather[i,:,4]=rng.gamma(0.6,2.0,d).astype(np.float32)
        weather[i,:,5]=np.maximum(0,2.0+0.12*(tmean-18)+rng.normal(0,.15,d))
        weather[i,:,6]=np.maximum(.1,2.0+rng.normal(0,.4,d))  # synthetic 2-m wind speed, m s-1
        cap=rng.uniform(.35,.55); rue=rng.uniform(.5,1.4); soil=rng.uniform(.25,.55); biomass=rng.uniform(30,120)
        capacity=5000+4000*cap
        truth["rue_g_mj"][i]=rue
        truth["biomass_capacity_g_m2"][i]=capacity
        truth["initial_soil_water"][i]=soil
        stress_start=int(rng.integers(max(1,d//5),max(2,d//2))); stress_len=int(rng.integers(8,min(24,max(9,d//5))))
        event_low=max(2,int(.55*d)); event_high=max(event_low+1,d-5); event_day=int(rng.integers(event_low,event_high))
        for t in range(d):
            # Independent bucket update; no RADIANT process equation is called.
            soil=np.clip(soil+(weather[i,t,4]-weather[i,t,5]*.65)/320+rng.normal(0,.002),.05,.58)
            stress=0.45 if stress_start<=t<stress_start+stress_len else 1.0
            temp_factor=np.exp(-((tmean[t]-27)/13)**2)
            seasonal=rng.uniform(.985,1.015)
            truth["seasonal_multiplier"][i,t]=seasonal
            biomass=max(1.,biomass+(rue*weather[i,t,0]*(.45+.5*soil)*temp_factor*stress*(1-biomass/capacity)-.001*biomass)*seasonal)
            event=1. if t==event_day else 0.
            if event: biomass*=rng.uniform(.12,.35)
            truth["biomass"][i,t]=biomass; truth["soil_water"][i,t]=soil
            truth["event"][i,t]=event; truth["stress"][i,t]=float(stress<1); truth["fapar"][i,t]=1-np.exp(-.00075*biomass)
    all_dates=[]
    for i in range(b):
        dates=[0];
        while dates[-1]<d-1: dates.append(min(d-1,dates[-1]+int(rng.integers(min_revisit,max_revisit+1))))
        all_dates.append(sorted(set(dates)))
    n=max(map(len,all_dates)); k=8; q=4
    refl=np.zeros((b,n,k),np.float32); rmask=np.zeros((b,n,k),bool); sid=np.zeros((b,n),np.int64)
    dayix=np.zeros((b,n),np.int64); qa=np.zeros((b,n,q),np.float32); token=np.zeros((b,n),bool)
    sun=np.zeros((b,n),np.float32); view=np.zeros((b,n),np.float32); relaz=np.zeros((b,n),np.float32)
    cloud_truth=np.zeros((b,n),bool)
    for i,dates in enumerate(all_dates):
        for j,t in enumerate(dates):
            token[i,j]=True; dayix[i,j]=t; sid[i,j]=int(rng.integers(0,2))
            canopy=truth["fapar"][i,t]; stress=truth["stress"][i,t]
            base=np.array([.10-.025*canopy,.14-.035*canopy,.18-.08*canopy,
                .12+.52*canopy,.30-.18*canopy,.27-.16*canopy,.25-.14*canopy,.22-.12*canopy])
            # Stress alters visible/NIR reflectance subtly; cloud contamination has a separate spectral shape.
            base[2]*=(1+.05*stress); base[3]*=(1-.08*stress)
            cloud=rng.random()<cloud_probability; cloud_truth[i,j]=cloud
            if cloud: base=.75*base+.25*np.array([.72,.78,.82,.80,.76,.72,.70,.68])
            refl[i,j]=np.clip(base+rng.normal(0,.018,k),0,1); rmask[i,j]=True
            qa[i,j]=[float(cloud),float(rng.random()<.05),float(rng.random()<.03),float(sid[i,j])]
            zen,az=solar_angles_noaa((t%365)+1,10.5,30.5,49.5)
            sun[i,j]=float(zen); view[i,j]=0.; relaz[i,j]=float(az)
    batch=TokenBatch(refl,sid,dayix,qa,rmask,token,weather,np.ones_like(weather,dtype=bool),
       {"Rs":"MJ m-2 d-1","Tmin":"degC","Tmax":"degC","Tmean":"degC","P":"mm d-1","ET0":"mm d-1","u2":"m s-1"},
       platform_id=np.where(sid == 0, 0, 2),
       sun_zenith_deg=sun,view_zenith_deg=view,relative_azimuth_deg=relaz,
       group_id=np.asarray([f"synthetic-pixel-{i:05d}" for i in range(b)]),
       metadata={"reflectance_unit":"1","qa_schema":["cloud","shadow","snow","sensor_proxy"],
                 "column_names":["blue","green","red","nir","swir1","swir2","rededge1","rededge2"],"domain":"independent_synthetic_twin"})
    truth["cloud_contamination"]=cloud_truth
    return TwinData(batch,truth,int(seed))



def recover_twin_growth_parameters(twin: TwinData, pixel_index: int, *, fapar_noise_std=0.0, seed=0):
    """Recover RUE and biomass capacity from the independent twin's optical fAPAR series.

    This is an oracle/identifiability probe, not a RADIANT-model score: soil water,
    stress timing, and event days are treated as known covariates. Biomass is
    inferred by inverting the twin's documented saturating fAPAR observation.
    """
    if not 0 <= pixel_index < twin.batch.reflectance.shape[0]:
        raise IndexError("pixel_index outside twin")
    if fapar_noise_std < 0:
        raise ValueError("fAPAR noise standard deviation must be non-negative")
    truth=twin.truth; i=int(pixel_index)
    rng=np.random.default_rng(seed)
    observed=np.asarray(truth["fapar"][i],float).copy()
    if fapar_noise_std:
        observed=np.clip(observed+rng.normal(0,fapar_noise_std,observed.shape),1e-6,1-1e-6)
    biomass=-np.log1p(-np.clip(observed,1e-6,1-1e-6))/.00075
    weather=np.asarray(twin.batch.weather[i],float)
    soil=np.asarray(truth["soil_water"][i],float)
    stress=np.asarray(truth["stress"][i],float)
    event=np.asarray(truth["event"][i],bool)
    seasonal=np.asarray(truth["seasonal_multiplier"][i],float)
    tmean=weather[:,3]
    temp_factor=np.exp(-((tmean-27)/13)**2)
    stress_factor=1-.55*stress
    # The current-day event is a discontinuous removal; omit those transitions.
    valid=(~event[1:])&(weather[1:,0]>0)&np.isfinite(biomass[1:])&np.isfinite(biomass[:-1])
    prev=biomass[:-1][valid]
    delta=biomass[1:][valid]-prev
    mult=seasonal[1:][valid]
    q=(weather[1:,0][valid]*(.45+.5*soil[1:][valid])*
       temp_factor[1:][valid]*stress_factor[1:][valid]*mult)
    y=delta+.001*prev*mult
    design=np.column_stack((q,-q*prev))
    if design.shape[0]<3:
        raise ValueError("insufficient event-free transitions for parameter recovery")
    beta,_,rank,singular=np.linalg.lstsq(design,y,rcond=None)
    condition=float(singular[0]/singular[-1]) if singular.size and singular[-1]>0 else float("inf")
    if rank<2 or beta[0]<=0 or beta[1]<=0:
        raise ValueError("RUE/capacity are not identifiable from this twin sequence")
    estimate_rue=float(beta[0]); estimate_capacity=float(beta[0]/beta[1])
    return {"status":"RECOVERED","claim":"independent-twin oracle probe; known soil/stress covariates",
            "pixel_index":i,"n_transitions":int(design.shape[0]),"design_rank":int(rank),
            "condition_number":condition,"estimated_rue_g_mj":estimate_rue,
            "estimated_capacity_g_m2":estimate_capacity,
            "true_rue_g_mj":float(truth["rue_g_mj"][i]),
            "true_capacity_g_m2":float(truth["biomass_capacity_g_m2"][i]),
            "rue_abs_error":abs(estimate_rue-float(truth["rue_g_mj"][i])),
            "capacity_abs_error":abs(estimate_capacity-float(truth["biomass_capacity_g_m2"][i]))}
