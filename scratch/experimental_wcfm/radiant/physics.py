"""Differentiable daily process equations and optional SAR observation operator."""
from __future__ import annotations
import math
import torch

STATE_NAMES=("B","Cab","Cw","theta_root","theta_surface","f_water","R_brown")
EVENT_NAMES=("planting","canopy_removal","irrigation","flood","unknown")


def growth_rhs(epsilon,apar_mj_m2_d,temp_factor,water_factor):
    """Plain growth RHS [g dry matter m-2 d-1], independent of any observed target."""
    return epsilon*apar_mj_m2_d*temp_factor*water_factor


def _bounded(x,lo,hi): return lo+(hi-lo)*torch.sigmoid(x)


def decode_traits(raw):
    """Map unconstrained outputs to conservative literature-initialized ranges.

    These ranges are priors for code experiments, not local calibrated values.
    """
    theta_wp=_bounded(raw[...,6],0.04,0.22)
    theta_fc=theta_wp+(0.42-theta_wp)*torch.sigmoid(raw[...,5])
    return {
        "epsilon":_bounded(raw[...,0],0.5,3.0),       # g DM / MJ APAR
        "topt":_bounded(raw[...,1],22.0,38.0),
        "twidth":_bounded(raw[...,2],5.0,18.0),
        "sla":_bounded(raw[...,3],5.0,25.0),          # m2 leaf / kg DM
        "k_sen":_bounded(raw[...,4],0.0001,0.012),
        "theta_fc":theta_fc,
        "theta_wp":theta_wp,
        "z_root_m":_bounded(raw[...,7],0.3,2.0),
        "k_ext":_bounded(raw[...,8],0.25,0.85),
        "soil_vv":_bounded(raw[...,9],0.01,0.35),
        "soil_vh":_bounded(raw[...,10],0.005,0.2),
        "sla_chl":_bounded(raw[...,11],20.0,70.0),
        "car":_bounded(raw[...,12],2.0,20.0),
        "cbrown":_bounded(raw[...,13],0.0,1.0),
        "cm":_bounded(raw[...,14],0.003,0.03),
        "leaf_n":_bounded(raw[...,15],1.0,2.0),
        "lidfa":_bounded(raw[...,16],20.0,70.0),
        "soil_brightness":_bounded(raw[...,17],0.5,2.0),
    }


def initial_state(raw,traits):
    """Initial state B,Cab,Cw,theta_r,theta_s,fwater,R in physical units."""
    b=_bounded(raw[...,0],5.0,250.0)
    cab=_bounded(raw[...,1],5.0,80.0)
    cw=_bounded(raw[...,2],0.002,0.05)
    theta=_bounded(raw[...,3],0.02,0.55)
    theta=torch.maximum(theta,traits["theta_wp"]+1e-4)
    return torch.stack((b,cab,cw,theta,theta,torch.zeros_like(b),torch.zeros_like(b)),dim=-1)


def process_step(state,weather,traits,events=None,residual=None,*,par_fraction=0.48,fapar_k=0.38,
                 canopy_removal_fraction=0.70,residue_return_fraction=0.70):
    """One-day differentiable step.

    Weather order is `[Rs_MJ_m2_d, Tmin_C, Tmax_C, Tmean_C, P_mm_d, ET0_mm_d]`.
    Event channels follow EVENT_NAMES and are expected probabilities in [0,1].
    Harvest fractions are provisional explicit assumptions in [0,1].
    Returns next state and interpretable flux diagnostics.
    """
    if not 0 <= canopy_removal_fraction <= 1 or not 0 <= residue_return_fraction <= 1:
        raise ValueError("canopy removal and residue-return fractions must be in [0,1]")
    B,Cab,Cw,theta_r,theta_s,flood,R=state.unbind(-1)
    Rs,tmin,tmax,tmean,precip,et0=weather.unbind(-1)
    if events is None: events=torch.zeros((*state.shape[:-1],len(EVENT_NAMES)),device=state.device,dtype=state.dtype)
    events=events.clamp(0,1)
    _,removal,irrigation,flood_event,_=events.unbind(-1)
    if residual is None: residual=torch.zeros_like(state)
    # Smooth cardinal-temperature response and Beer-Lambert absorption.
    fT=torch.exp(-((tmean-traits["topt"])/traits["twidth"])**2)
    lai=(traits["sla"]*B*1e-4).clamp(0,8)
    fapar=1-torch.exp(-traits["k_ext"]*lai)
    apar=(par_fraction*Rs.clamp_min(0))*fapar
    rel=((theta_r-traits["theta_wp"])/(traits["theta_fc"]-traits["theta_wp"]).clamp_min(1e-3)).clamp(0,1)
    fW=rel
    growth=growth_rhs(traits["epsilon"],apar,fT,fW)
    senescence=traits["k_sen"]*B*torch.sigmoid((tmean-18.0)/4.0)
    kc=(0.35+0.85*(1-torch.exp(-0.55*lai))).clamp(0.2,1.3)
    ks=((theta_r-traits["theta_wp"])/(0.5*(traits["theta_fc"]-traits["theta_wp"]).clamp_min(1e-3))).clamp(0,1)
    et_demand=kc*ks*et0.clamp_min(0)
    zmm=(traits["z_root_m"]*1000).clamp_min(100)
    irrigation_mm=25.0*irrigation
    infiltr=precip.clamp_min(0)*(1-flood*0.25)+irrigation_mm
    drainage=((theta_r-traits["theta_fc"]).clamp_min(0)*zmm*0.08)
    # Actual ET cannot extract more water than is available above the model's
    # lower soil-water bound after infiltration and drainage.
    available_mm=((theta_r-0.02).clamp_min(0)*zmm+infiltr-drainage).clamp_min(0)
    et_act=torch.minimum(et_demand,available_mm)
    delta_theta=(infiltr-et_act-drainage)/zmm
    theta_raw=theta_r+delta_theta
    runoff=(theta_raw-0.60).clamp_min(0)*zmm
    theta_next=theta_raw.clamp(min=0.02,max=0.60)
    water_balance_error=(theta_next-theta_r)*zmm-(infiltr-et_act-drainage-runoff)
    # Surface pool receives rain and exchanges with root zone; diagnostic state only.
    theta_s_next=(theta_s+precip.clamp_min(0)/250.0-0.025*(theta_s-theta_r)-0.02).clamp(0.02,0.60)
    B_next=(B+growth-senescence).clamp(0,6000)
    Cab_next=(Cab+0.015*(45-Cab)*fW-0.008*(Cab-5)*(1-fT)).clamp(5,80)
    Cw_next=(Cw+0.0004*(0.025-Cw)*fW-0.0002*(Cw-0.002)*(1-fW)).clamp(0.002,0.05)
    flood_next=(flood*math.exp(-1/7)).clamp(0,1)
    residue_decay=R*(1-math.exp(-1/180))
    # Senesced biomass moves into the dead/brown pool; decomposition is explicit.
    R_next=(R-residue_decay+senescence).clamp(0,3000)
    biomass_balance_error=B_next+R_next-(B+R+growth-residue_decay)
    # Explicitly account for stock-cap losses. A clipped stock is not silently
    # treated as conserved: the excess is reported as an outflow in the ledger.
    biomass_clip_loss=(B+growth-senescence-B_next).clamp_min(0)
    residue_clip_loss=(R-residue_decay+senescence-R_next).clamp_min(0)
    continuous_clip_loss=biomass_clip_loss+residue_clip_loss
    continuous_mass_balance_error=(B_next+R_next+residue_decay+continuous_clip_loss
                                   -(B+R+growth))
    nxt=torch.stack((B_next,Cab_next,Cw_next,theta_next,theta_s_next,flood_next,R_next),dim=-1)
    # Event jumps (expected relaxed effects), applied after continuous dynamics.
    # Planting is an event indicator, not an instantaneous biomass destruction term.
    # Canopy removal transfers a declared fraction of standing biomass to residue;
    # the remainder is treated as exported biomass. These coefficients are
    # experimental bookkeeping assumptions, not locally measured harvest factors.
    biomass_before_event=nxt[...,0]
    removal_fraction=float(canopy_removal_fraction)*removal.clamp(0,1)
    removed_biomass=biomass_before_event*removal_fraction
    residue_input=removed_biomass*float(residue_return_fraction)
    exported_biomass=removed_biomass-residue_input
    residue_before_event=nxt[...,6]
    Bp=(biomass_before_event-removed_biomass).clamp(0,6000)
    residue_raw_event=residue_before_event+residue_input
    biomass_raw_event=biomass_before_event-removed_biomass
    Rp=residue_raw_event.clamp(0,3000)
    Bp=biomass_raw_event.clamp(0,6000)
    event_clip_loss=(biomass_raw_event-Bp).clamp_min(0)+(residue_raw_event-Rp).clamp_min(0)
    event_mass_balance_error=Bp+Rp+exported_biomass-(biomass_before_event+residue_before_event)
    event_mass_balance_error_closed=(Bp+Rp+exported_biomass+event_clip_loss
                                     -(biomass_before_event+residue_before_event))
    final_mass_balance_error=(Bp+Rp+residue_decay+continuous_clip_loss+
                              event_clip_loss+exported_biomass-(B+R+growth))
    thp=nxt[...,3]
    fp=(nxt[...,5]+flood_event*(1-nxt[...,5])).clamp(0,1)
    # Planting and unknown-event probabilities do not impose arbitrary state jumps.
    nxt=torch.stack((Bp,nxt[...,1],nxt[...,2],thp,nxt[...,4],fp,Rp),dim=-1)
    # Bounded model discrepancy, explicitly available for penalty/share diagnostics.
    scale=torch.tensor([25.,1.,0.002,0.005,0.005,0.02,2.],device=state.device,dtype=state.dtype)
    # Discrepancy corrections may adjust biochemical/memory states only.
    # Conserved biomass, root-zone water and residue stocks require explicit fluxes.
    residual_mask=torch.tensor([0.,1.,1.,0.,0.,1.,0.],device=state.device,dtype=state.dtype)
    g=0.1*scale*torch.tanh(residual)*residual_mask
    nxt=torch.stack((nxt[...,0]+g[...,0],nxt[...,1]+g[...,1],nxt[...,2]+g[...,2],
                     nxt[...,3]+g[...,3],nxt[...,4]+g[...,4],nxt[...,5]+g[...,5],nxt[...,6]+g[...,6]),dim=-1)
    # Smooth bounds keep valid ranges and finite gradients; clipping is a safety envelope.
    lo=torch.tensor([0.,5.,0.002,0.02,0.02,0.,0.],device=state.device,dtype=state.dtype)
    hi=torch.tensor([6000.,80.,0.05,0.60,0.60,1.,3000.],device=state.device,dtype=state.dtype)
    nxt=torch.maximum(torch.minimum(nxt,hi),lo)
    return nxt,{"fT":fT,"fAPAR":fapar,"fW":fW,"APAR":apar,"growth":growth,
                "senescence":senescence,"ET":et_act,"runoff":runoff,
                "infiltration_mm":infiltr,"drainage_mm":drainage,"root_zone_capacity_mm":zmm,
                "water_delta_mm":delta_theta*zmm,"water_balance_error_mm":water_balance_error,"irrigation_mm":irrigation_mm,
                "biomass_balance_error":biomass_balance_error,
                "continuous_mass_balance_error":continuous_mass_balance_error,
                "event_mass_balance_error":event_mass_balance_error,
                "event_mass_balance_error_closed":event_mass_balance_error_closed,
                "final_mass_balance_error":final_mass_balance_error,
                "biomass_clip_loss":biomass_clip_loss,"residue_clip_loss":residue_clip_loss,
                "continuous_clip_loss":continuous_clip_loss,"event_clip_loss":event_clip_loss,
                "biomass_pre_event":biomass_before_event,"residue_pre_event":residue_before_event,
                "biomass_post_event":Bp,"residue_post_event":Rp,
                "residue_input":residue_input,"biomass_exported":exported_biomass,
                "residue_decay":residue_decay,"residual":g}


def rollout(initial,weather,traits,events=None,residuals=None,residual_fn=None,**kwargs):
    """Daily Euler rollout; optional residual_fn receives current state and forcing."""
    if residuals is not None and residual_fn is not None:
        raise ValueError("provide residuals or residual_fn, not both")
    states=[initial]; diagnostics=[]
    for t in range(weather.shape[1]):
        ev=None if events is None else events[:,t]
        if residual_fn is not None:
            res=residual_fn(states[-1],weather[:,t],t)
        else:
            res=None if residuals is None else residuals[:,t]
        nxt,d=process_step(states[-1],weather[:,t],traits,ev,res,**kwargs)
        states.append(nxt); diagnostics.append(d)
    return torch.stack(states[1:],dim=1),{k:torch.stack([d[k] for d in diagnostics],dim=1) for k in diagnostics[0]}


def wcm_backscatter(lai,leaf_water,theta_surface,incidence_deg,a_vv=1.2,b_vv=0.18,
                    a_vh=0.7,b_vh=0.14,soil_vv=0.12,soil_vh=0.06):
    """Differentiable Water Cloud Model in linear power; returns VV,VH power."""
    theta=torch.deg2rad(incidence_deg).clamp(min=1e-3,max=math.pi/2-1e-3)
    cos=theta.cos().clamp_min(1e-3)
    v1=lai.clamp_min(0)
    v2=(leaf_water.clamp_min(0)*lai.clamp_min(0))
    out=[]
    for a,b,soil in ((a_vv,b_vv,soil_vv),(a_vh,b_vh,soil_vh)):
        gamma2=torch.exp(-2*b*v2/cos)
        vegetation=a*v1*cos*(1-gamma2)
        soil_term=gamma2*(soil+0.5*theta_surface.clamp(0,0.6))
        out.append((vegetation+soil_term).clamp_min(1e-8))
    return torch.stack(out,dim=-1)
