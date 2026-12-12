"""Compact amortized RADIANT model with daily physics and observation heads."""
from __future__ import annotations
from dataclasses import dataclass,replace
import torch
from torch import nn

from .config import RadiantConfig
from .data import TokenBatch,validate_token_batch
from .physics import decode_traits,initial_state,rollout,wcm_backscatter

PLATFORM_DECODER_KEYS = {0: "L8_OLI", 1: "L9_OLI", 2: "S2A_MSI", 3: "S2B_MSI", 4: "S2C_MSI"}


@dataclass
class RadiantOutput:
    states: torch.Tensor                 # [B,D,7] physical daily states
    traits: dict[str,torch.Tensor]
    event_logits: torch.Tensor           # [B,D,5]
    event_prob: torch.Tensor
    contamination_logits: torch.Tensor  # [B,N,3] cloud, shadow, dust
    contamination_prob: torch.Tensor
    optical_prediction: torch.Tensor|None
    sar_prediction_linear: torch.Tensor|None
    diagnostics: dict[str,torch.Tensor]
    encoder_features: torch.Tensor


class TimeAwareEncoder(nn.Module):
    """Small Transformer encoder with continuous acquisition-time embeddings."""
    def __init__(self,n_bands,n_qa,n_weather,d_model=64,layers=2):
        super().__init__(); self.sensor=nn.Embedding(3,8)
        in_dim=n_bands*2+2*n_qa+8+2*n_weather+5
        self.input=nn.Linear(in_dim,d_model)
        enc=nn.TransformerEncoderLayer(d_model=d_model,nhead=4,dim_feedforward=2*d_model,
            dropout=0.0,batch_first=True,activation="gelu",norm_first=True)
        self.encoder=nn.TransformerEncoder(enc,num_layers=layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(d_model)
    def forward(self,batch:TokenBatch):
        x=torch.as_tensor(batch.reflectance,dtype=torch.float32)
        bmask=torch.as_tensor(batch.reflectance_mask,dtype=torch.bool,device=x.device)
        qa=torch.as_tensor(batch.qa,dtype=x.dtype,device=x.device)
        mask=torch.as_tensor(batch.token_mask,dtype=torch.bool,device=x.device)
        sid=torch.as_tensor(batch.sensor_id,dtype=torch.long,device=x.device)
        day=torch.as_tensor(batch.day_index,dtype=x.dtype,device=x.device)
        weather=torch.as_tensor(batch.weather,dtype=x.dtype,device=x.device)
        wm=torch.as_tensor(batch.weather_mask,dtype=torch.bool,device=x.device)
        # QA can include missing bits, so invalid values are represented with a mask-like zero plus valid flag.
        qa_valid=torch.isfinite(qa); qa=torch.nan_to_num(qa,nan=0.,posinf=0.,neginf=0.)
        # A token hidden for masked reconstruction must not feed its own
        # reflectance back in: values and band flags are kept for visible tokens only.
        seen=bmask&mask.unsqueeze(-1)
        safe_x=torch.nan_to_num(x,nan=0.,posinf=0.,neginf=0.)*seen.to(x.dtype)
        safe_w=torch.nan_to_num(weather,nan=0.,posinf=0.,neginf=0.)
        gather=day.long().clamp(0,weather.shape[1]-1).unsqueeze(-1).expand(-1,-1,weather.shape[-1])
        w_at=torch.gather(safe_w,1,gather); wm_at=torch.gather(wm,1,gather)
        n=x.shape[1]
        # Continuous elapsed-time representation; no month/cycle label.
        elapsed=day-day.masked_fill(~mask,torch.inf).amin(dim=1,keepdim=True)
        elapsed=torch.nan_to_num(elapsed,nan=0.,posinf=0.)
        rel=(day-elapsed).clamp_min(0)
        tenc=torch.stack((torch.log1p(rel),torch.sin(rel/16),torch.cos(rel/16),
                          torch.sin(rel/64),torch.cos(rel/64)),dim=-1)
        inp=torch.cat((safe_x,seen.to(x.dtype),qa,qa_valid.to(x.dtype),self.sensor(sid.clamp(0,2)),
                       w_at,wm_at.to(x.dtype),tenc),dim=-1)
        h=self.input(inp); h=self.encoder(h,src_key_padding_mask=~mask); h=self.norm(h)
        weights=mask.to(h.dtype).unsqueeze(-1)
        pooled=(h*weights).sum(dim=1)/weights.sum(dim=1).clamp_min(1)
        return h,pooled


class RADIANTModel(nn.Module):
    """RADIANT v0.1 architecture. A validated optical emulator is required for fitting."""
    def __init__(self,n_bands,n_qa,config:RadiantConfig|None=None,optical_decoder:nn.Module|None=None):
        super().__init__(); self.config=(config or RadiantConfig()).validate()
        self.optical_decoder=optical_decoder
        d=self.config.d_model
        self.encoder=TimeAwareEncoder(n_bands,n_qa,7,d,self.config.encoder_layers)
        self.trait_head=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,18))
        self.initial_head=nn.Linear(d,4)
        self.contamination_head=nn.Sequential(nn.Linear(d,d//2),nn.GELU(),nn.Linear(d//2,3))
        self.event_head=nn.Sequential(nn.Linear(d+7,d),nn.GELU(),nn.Linear(d,len(("planting","canopy_removal","irrigation","flood","unknown"))))
        self.residual_head=nn.Sequential(nn.Linear(d+6+7,d),nn.Tanh(),nn.Linear(d,7))
        self._n_bands=n_bands

    def parameter_count(self): return sum(p.numel() for p in self.parameters())

    def _optical_features(self,states,traits,batch):
        device=states.device; dtype=states.dtype
        idx=torch.as_tensor(batch.day_index,dtype=torch.long,device=device).clamp(0,states.shape[1]-1)
        st=torch.gather(states,1,idx.unsqueeze(-1).expand(-1,-1,states.shape[-1]))
        B,Cab,Cw,theta_r,theta_s,flood,R=st.unbind(-1)
        lai=(traits["sla"].unsqueeze(-1)*B*1e-4).clamp(0,8)
        shape=B.shape
        def expanded(name): return traits[name].unsqueeze(-1).expand(shape)
        zeros=torch.zeros_like(B)
        n=expanded("leaf_n"); car=expanded("car"); cbrown=expanded("cbrown")
        cm=expanded("cm"); lidfa=expanded("lidfa"); hspot=torch.full_like(B,.01)
        ant=zeros; alpha=torch.full_like(B,40.0); soil_brightness=expanded("soil_brightness")
        tts=getattr(batch,"sun_zenith_deg",None)
        tto=getattr(batch,"view_zenith_deg",None); psi=getattr(batch,"relative_azimuth_deg",None)
        if tts is None: tts=torch.full_like(B,30.)
        else: tts=torch.as_tensor(tts,device=device,dtype=dtype)
        if tto is None: tto=torch.zeros_like(B)
        else: tto=torch.as_tensor(tto,device=device,dtype=dtype)
        if psi is None: psi=torch.zeros_like(B)
        else: psi=torch.as_tensor(psi,device=device,dtype=dtype)
        # PROSAIL reference feature order: N,Cab,Car,Cbrown,Cw,Cm,LAI,LIDFa,hspot,TTS,TTO,psi,ant,alpha,soil_brightness.
        return torch.stack((n,Cab,car,cbrown,Cw,cm,lai,lidfa,hspot,tts,tto,psi,ant,alpha,soil_brightness),dim=-1)

    def _decode_optical(self, features, batch):
        """Route each optical token to its platform-specific, gate-passed SRF emulator."""
        if batch.platform_id is None:
            raise ValueError("optical observation operator requires per-token platform_id")
        platform = torch.as_tensor(batch.platform_id, dtype=torch.long, device=features.device)
        token_mask = torch.as_tensor(batch.token_mask, dtype=torch.bool, device=features.device)
        sensor = torch.as_tensor(batch.sensor_id, dtype=torch.long, device=features.device)
        # Decode every token that has a target: visible ones, and ones hidden
        # for masked reconstruction (token_mask False, reflectance_mask True).
        # Without the second group the masked-observation loss would compare
        # zeros with the observation it is meant to reconstruct.
        band_mask = getattr(batch, "reflectance_mask", None)
        has_target = token_mask if band_mask is None else token_mask | torch.as_tensor(
            band_mask, dtype=torch.bool, device=features.device).any(dim=-1)
        optical_mask = has_target & (sensor != 2)  # S1 has no optical decoder.
        output = features.new_zeros((*features.shape[:2], self._n_bands))
        active_ids = torch.unique(platform[optical_mask]).tolist() if optical_mask.any() else []
        if not active_ids:
            return output
        if isinstance(self.optical_decoder, nn.ModuleDict):
            for platform_id in active_ids:
                key = PLATFORM_DECODER_KEYS.get(int(platform_id))
                if key is None or key not in self.optical_decoder:
                    raise RuntimeError(f"no R0 decoder registered for platform_id={platform_id}")
                decoder = self.optical_decoder[key]
                if getattr(decoder, "platform_id", None) != int(platform_id):
                    raise RuntimeError(f"{key}: decoder/platform identity mismatch")
                if not getattr(decoder, "radiant_gate_passed", False):
                    raise RuntimeError(f"{key}: R0 PROSAIL gates have not passed")
                selected = optical_mask & (platform == int(platform_id))
                prediction = decoder(features[selected])
                if prediction.ndim != 2 or prediction.shape[-1] != self._n_bands:
                    raise ValueError(f"{key}: decoder must emit exactly {self._n_bands} shared HLS bands")
                output[selected] = prediction
            return output
        if len(active_ids) != 1:
            raise RuntimeError("mixed-platform optical batch requires a platform-specific decoder bank")
        platform_id = int(active_ids[0])
        if getattr(self.optical_decoder, "platform_id", None) != platform_id:
            raise RuntimeError("single optical decoder platform does not match batch platform_id")
        if not getattr(self.optical_decoder, "radiant_gate_passed", False):
            raise RuntimeError("R0 PROSAIL emulator gates have not passed; optical physics loss is blocked")
        selected = optical_mask
        prediction = self.optical_decoder(features[selected])
        if prediction.ndim != 2 or prediction.shape[-1] != self._n_bands:
            raise ValueError(f"optical decoder must emit exactly {self._n_bands} shared HLS bands")
        output[selected] = prediction
        return output

    def forward(self,batch:TokenBatch,*,temperature=None):
        validate_token_batch(batch,require_s1=self.config.sar_enabled,require_incidence=self.config.sar_enabled)
        token_h,pooled=self.encoder(batch)
        raw_traits=self.trait_head(pooled); traits=decode_traits(raw_traits)
        s0=initial_state(self.initial_head(pooled),traits)
        weather=torch.as_tensor(batch.weather,dtype=pooled.dtype,device=pooled.device)
        ctx=pooled.unsqueeze(1).expand(-1,weather.shape[1],-1)
        event_logits=self.event_head(torch.cat((ctx,weather),dim=-1))
        temp=self.config.event_temperature if temperature is None else float(temperature)
        event_prob=torch.sigmoid(event_logits/temp)
        # State-conditioned discrepancy correction: each daily residual sees
        # the current physical state rather than a constant zero placeholder.
        def residual_fn(state_t,weather_t,t):
            return self.residual_head(torch.cat((ctx[:,t],weather_t,state_t),dim=-1))
        states,diag=rollout(s0,weather[...,:6],traits,event_prob,
                           residual_fn=residual_fn,
                           par_fraction=self.config.par_fraction,fapar_k=self.config.fapar_k,
                           canopy_removal_fraction=self.config.canopy_removal_fraction,
                           residue_return_fraction=self.config.residue_return_fraction)
        contamination_logits=self.contamination_head(token_h)
        contamination_prob=torch.sigmoid(contamination_logits)
        optical=None
        if self.optical_decoder is not None:
            if batch.sun_zenith_deg is None or batch.view_zenith_deg is None or batch.relative_azimuth_deg is None:
                raise ValueError("optical observation operator requires solar/view/relative-azimuth angles")
            optical=self._decode_optical(self._optical_features(states,traits,batch),batch)
        sar=None
        if self.config.sar_enabled:
            idx=torch.as_tensor(batch.day_index,dtype=torch.long,device=pooled.device).clamp(0,states.shape[1]-1)
            st=torch.gather(states,1,idx.unsqueeze(-1).expand(-1,-1,states.shape[-1]))
            B,Cab,Cw,tr,ts,flood,R=st.unbind(-1)
            lai=(traits["sla"].unsqueeze(-1)*B*1e-4).clamp(0,8)
            inc=torch.as_tensor(batch.incidence_deg,dtype=pooled.dtype,device=pooled.device)
            sar=wcm_backscatter(lai,Cw,ts,inc,soil_vv=traits["soil_vv"].unsqueeze(-1),
                                soil_vh=traits["soil_vh"].unsqueeze(-1))
        return RadiantOutput(states,traits,event_logits,event_prob,contamination_logits,
                             contamination_prob,optical,sar,diag,pooled)

    def causal_nowcast(self,batch:TokenBatch,cutoff_day:int):
        """Re-encode only observations available by cutoff; weather may remain causal."""
        day=torch.as_tensor(batch.day_index)
        mask=torch.as_tensor(batch.token_mask,dtype=torch.bool,device=day.device)&(day<=int(cutoff_day))
        if not bool(mask.any(dim=1).all()): raise ValueError("each sequence needs an observation at/before cutoff")
        prefix=replace(batch,token_mask=mask)
        return self(prefix)

    def true_forecast(self,batch:TokenBatch,cutoff_day:int,horizon_days:int):
        if horizon_days<1: raise ValueError("forecast horizon must be positive")
        metadata=batch.metadata or {}
        issue=batch.weather_issue_day
        if metadata.get("weather_source_kind")!="forecast" or issue is None:
            raise RuntimeError("true forecast requires weather_source_kind='forecast' and per-day weather_issue_day")
        issue=torch.as_tensor(issue)
        end=min(int(cutoff_day)+int(horizon_days),batch.weather.shape[1])
        if issue.ndim!=2 or issue.shape!=batch.weather.shape[:2]:
            raise ValueError("weather issue-day metadata must align with [batch, daily weather]")
        future_issue=issue[:,int(cutoff_day)+1:end]
        if future_issue.numel()==0 or torch.any(future_issue>int(cutoff_day)):
            raise RuntimeError("future forcing was not issued/available by forecast origin")
        out=self.causal_nowcast(batch,cutoff_day)
        end=min(int(cutoff_day)+int(horizon_days),out.states.shape[1])
        return out.states[:,int(cutoff_day):end],out
