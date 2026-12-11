"""Independent NumPy synthetic generator for CPGNet falsification tests."""
from dataclasses import dataclass
import numpy as np

@dataclass
class SyntheticBatch:
    observations: np.ndarray
    forcing: np.ndarray
    dt_days: np.ndarray
    observation_mask: np.ndarray
    feature_mask: np.ndarray
    forcing_mask: np.ndarray
    sensor_ids: np.ndarray
    latent_biomass_proxy: np.ndarray
    anomaly_mask: np.ndarray
    management_event_mask: np.ndarray
    phenology_proxy: np.ndarray

def make_synthetic_batch(batch_size=16,steps=48,features=4,seed=7,
                         anomaly_probability=.25,missing_probability=.15,
                         missing_weather_probability=.08):
    if batch_size<1 or steps<3 or features<1:
        raise ValueError("batch_size/features positive and steps >= 3 required")
    if not (0<=anomaly_probability<=1 and 0<=missing_probability<1 and 0<=missing_weather_probability<1):
        raise ValueError("probabilities out of range")
    rng=np.random.default_rng(seed)
    obs=np.zeros((batch_size,steps,features),np.float32)
    forcing=np.zeros((batch_size,steps,3),np.float32)
    dt=np.zeros((batch_size,steps),np.float32)
    biomass=np.zeros((batch_size,steps),np.float32)
    anomaly=np.zeros((batch_size,steps),bool); management=np.zeros((batch_size,steps),bool)
    phase=np.zeros((batch_size,steps),np.float32)
    for i in range(batch_size):
        b=float(rng.uniform(.15,.35)); velocity=0.; period=int(rng.integers(18,34))
        for k in range(steps):
            delta=float(rng.uniform(8,20)) if k else 0.
            dt[i,k]=delta
            apar=float(rng.uniform(.3,1.2)); ft=float(rng.uniform(.55,1.))
            forcing[i,k]=[apar,ft,0.]
            phase[i,k]=(k%period)/float(period)
            seasonal=float(np.sin(2*np.pi*(k/steps)+rng.uniform(-.05,.05)))
            potential=.012*apar*ft*delta
            velocity=.7*velocity+potential-.004*delta*max(0.,seasonal)
            if k in (steps//3,2*steps//3):
                management[i,k]=True; b*=float(rng.uniform(.45,.7))
            if rng.random()<anomaly_probability and k>2 and not management[i,k]:
                velocity-=float(rng.uniform(.025,.07))*delta; anomaly[i,k]=True
            b=float(np.clip(b+velocity,.02,1.2)); biomass[i,k]=b
            signal=np.array([b,np.tanh(velocity*5),np.clip(phase[i,k],0,1),ft])
            obs[i,k]=signal[:features]+rng.normal(0,.025,size=features)
    sensor_ids=rng.integers(0,3,size=(batch_size,steps),dtype=np.int64)
    offsets=rng.normal(0,.015,size=(3,features)); obs+=offsets[sensor_ids].astype(np.float32)
    obs_mask=rng.random((batch_size,steps))>=missing_probability
    feature_mask=np.isfinite(obs)&(rng.random(obs.shape)>=missing_probability); obs[~feature_mask]=np.nan
    forcing_mask=np.ones(forcing.shape,dtype=bool)
    forcing_mask[:,:,:2]=rng.random(forcing[:,:,:2].shape)>=missing_weather_probability
    forcing[~forcing_mask]=np.nan
    return SyntheticBatch(obs,forcing,dt,obs_mask,feature_mask,forcing_mask,sensor_ids,biomass,anomaly,management,phase)
