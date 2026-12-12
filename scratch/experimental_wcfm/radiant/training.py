"""Memory-bounded CPU training, deterministic masking, checkpoint and manifest."""
from __future__ import annotations
from dataclasses import fields,replace
import hashlib,json,os,platform,subprocess,time,sys
from pathlib import Path
import numpy as np
import torch
from .config import RadiantConfig
from .data import TokenBatch,validate_token_batch
from .losses import masked_training_view,radiant_objective

TRAINING_MASK_MODES=("random","block","sensor","bands")  # future masking requires forecast-vintage forcing


def take_batch(batch:TokenBatch,indices):
    vals={}
    n=np.asarray(batch.reflectance).shape[0]
    for f in fields(batch):
        v=getattr(batch,f.name)
        if f.name in ("weather_units","metadata") or v is None: vals[f.name]=v; continue
        try:
            if len(v)==n: vals[f.name]=v[indices]
            else: vals[f.name]=v
        except (TypeError,IndexError): vals[f.name]=v
    return TokenBatch(**vals)


def minibatches(batch:TokenBatch,batch_size:int,*,shuffle=False,seed=0):
    n=np.asarray(batch.reflectance).shape[0]; ix=np.arange(n)
    if shuffle: np.random.default_rng(seed).shuffle(ix)
    for start in range(0,n,batch_size): yield take_batch(batch,ix[start:start+batch_size])


def _source_hashes():
    root=Path(__file__).resolve().parent
    result={}
    for p in sorted(root.glob("*.py")):
        result[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    return result


def _sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()


def _batch_source_sha256(source):
    h=hashlib.sha256(); count=0
    for batch in source:
        count+=1
        for f in fields(batch):
            value=getattr(batch,f.name)
            h.update(f.name.encode()+b"\\0")
            if value is None: h.update(b"none"); continue
            if f.name in ("metadata","weather_units"):
                h.update(json.dumps(value,sort_keys=True,default=str).encode()); continue
            a=np.asarray(value)
            h.update(str(a.dtype).encode()+repr(a.shape).encode()+np.ascontiguousarray(a).tobytes())
    if count==0: raise ValueError("empty chunk source")
    return h.hexdigest()


def _decoder_state_sha256(decoder):
    """SHA-256 of each platform decoder's tensors: an R0 verdict describes exactly these."""
    if not isinstance(decoder, torch.nn.ModuleDict):
        return {}
    return {key: hashlib.sha256(b"".join(t.detach().cpu().contiguous().numpy().tobytes()
            for t in module.state_dict().values())).hexdigest() for key, module in decoder.items()}


def _progress_iter(source, epoch, epochs):
    """Chunk-level progress bar when tqdm is installed; the source itself is unchanged."""
    try:
        from tqdm import tqdm
    except ImportError:
        return source
    return tqdm(source, total=len(source) if hasattr(source, "__len__") else None,
                desc=f"radiant epoch {epoch}/{epochs}", unit="chunk", mininterval=10.0)


def _git_provenance():
    """Bind run artifacts to the exact committed tree and any dirty/untracked content."""
    try:
        root = Path(subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], text=True, stderr=subprocess.DEVNULL
        ).strip())
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=root, text=True, stderr=subprocess.DEVNULL
        )
        diff = subprocess.check_output(
            ["git", "diff", "--binary", "HEAD"], cwd=root, stderr=subprocess.DEVNULL
        )
        untracked = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard"],
            cwd=root, text=True, stderr=subprocess.DEVNULL
        ).splitlines()
        diff_hash = hashlib.sha256()
        diff_hash.update(diff)
        for relative in untracked:
            path = root / relative
            if path.is_file():
                diff_hash.update(relative.encode("utf-8") + b"\\0")
                diff_hash.update(path.read_bytes())
        return {
            "git_sha": sha,
            "working_tree_dirty": bool(status.strip()),
            "git_status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest(),
            "git_diff_sha256": diff_hash.hexdigest(),
            "git_untracked_files": untracked,
        }
    except Exception:
        return {
            "git_sha": "unknown", "working_tree_dirty": True,
            "git_status_sha256": "unknown", "git_diff_sha256": "unknown",
            "git_untracked_files": [],
        }


def _batch_loss(model,batch,config,seed,train=True):
    mode=np.random.default_rng(seed).choice(TRAINING_MASK_MODES)
    context,hidden=masked_training_view(batch,seed,mode=mode,fraction=.15)
    output=model(context)
    weights={"observation":1.,"sar":1.,"dynamics":config.dynamics_weight,"prior":config.kl_weight,
             "events":config.event_sparsity_weight,"residual":config.residual_weight,
             "contamination":.05,"masked_observation":0.}
    losses=radiant_objective(output,context,weights=weights)
    if hidden.any():
        heldout_output=radiant_objective(output,batch,weights=weights,target_mask=hidden)
        total=losses["total"]+config.masked_observation_weight*heldout_output["masked_observation"]
        losses["masked_observation"]=heldout_output["masked_observation"]; losses["total"]=total
    return losses


def train_radiant(model,train_batches,val_batches,output_dir,*,config:RadiantConfig|None=None,
                  epochs=30,patience=5,lr=1e-3,seed=42,data_hashes=None,input_paths=None,run_kind="synthetic",
                  split_manifest=None,owner_authorized=False,resume=False):
    """Fit from iterables of TokenBatch chunks; long/full run is owner-controlled.

    This function does not load or mutate canonical data. `run_kind` is included
    in every artifact so twin and real evaluations cannot be conflated.
    `resume` continues from `checkpoints/last.pt` when its config, seed, run kind,
    data hashes and split match; one row per epoch goes to `progress.jsonl`.
    """
    cfg=(config or RadiantConfig(seed=seed)).validate(); seed=int(seed)
    if run_kind not in {"synthetic","real"}: raise ValueError("run_kind must be synthetic or real")
    if run_kind=="real" and (not owner_authorized or not data_hashes or not split_manifest):
        raise RuntimeError("real-data training requires owner authorization, input hashes and a locked split manifest")
    git_provenance = _git_provenance()
    if run_kind == "real" and (git_provenance["working_tree_dirty"] or git_provenance["git_sha"] == "unknown"):
        raise RuntimeError("real-data training requires a clean, identifiable git tree; dirty/untracked code is not reproducible")
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(cfg.num_threads)
    if model.parameter_count()>cfg.max_parameters: raise ValueError("RADIANT parameter budget exceeded")
    decoder = model.optical_decoder
    required_platform_decoders = {"L8_OLI", "L9_OLI", "S2A_MSI", "S2B_MSI", "S2C_MSI"}
    if decoder is None:
        raise RuntimeError("R0 PROSAIL emulator must pass before training RADIANT")
    if isinstance(decoder, torch.nn.ModuleDict):
        if not len(decoder) or any(not getattr(item, "radiant_gate_passed", False)
                                   for item in decoder.values()):
            raise RuntimeError("every registered platform decoder must pass its R0 PROSAIL gate")
        if run_kind == "real" and set(decoder.keys()) != required_platform_decoders:
            raise RuntimeError("real-data training requires all five platform-specific R0 decoders")
    elif run_kind == "real":
        raise RuntimeError("real-data training requires the complete five-platform decoder bank")
    elif not getattr(decoder, "radiant_gate_passed", False):
        raise RuntimeError("R0 PROSAIL emulator must pass before training RADIANT")
    # The R0 verdict belongs to exact weights. On real data the observation
    # operator must be frozen and its hashes are checked again after the last
    # step. Synthetic runs may fit test decoders; the manifest records whether
    # they changed.
    decoder_hashes = _decoder_state_sha256(decoder)
    if run_kind == "real" and isinstance(decoder, torch.nn.ModuleDict):
        trainable = [f"{key}.{name}" for key, item in decoder.items()
                     for name, parameter in item.named_parameters() if parameter.requires_grad]
        if trainable:
            raise RuntimeError("real-data training requires frozen R0 decoders (gate-passed weights "
                               "must not be fitted); trainable: " + ", ".join(trainable[:5]))
    if iter(train_batches) is train_batches or iter(val_batches) is val_batches:
        raise ValueError("train/validation inputs must be re-iterable chunk sources, not one-shot generators")
    batch_hashes=[]
    for source in (train_batches,val_batches):
        count=0
        for b in source:
            validate_token_batch(b,require_s1=cfg.sar_enabled,require_incidence=cfg.sar_enabled); count+=1
        if count==0: raise ValueError("training and validation chunks are required")
        batch_hashes.append(_batch_source_sha256(source))
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True); (out/"checkpoints").mkdir(exist_ok=True)
    data_sha256={**(data_hashes or {}),"train_batches":batch_hashes[0],"validation_batches":batch_hashes[1]}
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-5)
    best=float("inf"); best_state=None; stale=0; logs=[]; start=time.perf_counter()
    start_epoch=0; prior_seconds=0.0
    last_path,best_path=out/"checkpoints"/"last.pt",out/"checkpoints"/"best.pt"
    if resume and last_path.exists():
        saved=torch.load(last_path,map_location="cpu",weights_only=True)
        if (saved["config_sha256"]!=cfg.sha256() or int(saved["seed"])!=seed or saved["run_kind"]!=run_kind
                or saved["data_sha256"]!=data_sha256 or saved.get("split_manifest")!=split_manifest):
            raise RuntimeError("resume checkpoint belongs to another config, seed, run kind, data hash or split")
        model.load_state_dict(saved["state_dict"]); opt.load_state_dict(saved["optimizer"])
        best,stale,logs,start_epoch=float(saved["best"]),int(saved["stale"]),list(saved["logs"]),int(saved["epoch"])
        prior_seconds=float(saved["elapsed_seconds"])
        best_state=torch.load(best_path,map_location="cpu",weights_only=True)["state_dict"]
        progress_path=out/"progress.jsonl"
        if progress_path.exists():  # drop rows written after the epoch resumed from
            kept=[line for line in progress_path.read_text(encoding="utf-8").splitlines()
                  if line and json.loads(line)["epoch"]<=start_epoch]
            progress_path.write_text("".join(line+"\n" for line in kept),encoding="utf-8")
    if run_kind == "real" and _decoder_state_sha256(decoder)!=decoder_hashes:
        raise RuntimeError("optical decoder weights differ from the gate-passed checkpoint")
    for epoch in range(start_epoch,int(epochs)):
        t0=time.perf_counter(); model.train(); totals={}; count=0
        for bi,batch in enumerate(_progress_iter(train_batches,epoch+1,int(epochs))):
            losses=_batch_loss(model,batch,cfg,seed+epoch*100_003+bi)
            if not torch.isfinite(losses["total"]): raise FloatingPointError("non-finite RADIANT objective")
            opt.zero_grad(set_to_none=True); losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError("non-finite RADIANT gradients")
            opt.step(); count+=1
            for k,v in losses.items(): totals[k]=totals.get(k,0.)+float(v.detach())
        model.eval(); val_loss=0.; vn=0
        with torch.no_grad():
            for bi,batch in enumerate(val_batches):
                v=_batch_loss(model,batch,cfg,seed+9_000_001+bi,train=False)
                val_loss+=float(v["total"]); vn+=1
        val_loss/=max(vn,1)
        row={"epoch":epoch+1,"train":{k:v/max(count,1) for k,v in totals.items()},
             "validation_total":val_loss,"train_seconds":time.perf_counter()-t0}
        logs.append(row)
        if val_loss<best:
            best=val_loss; stale=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else: stale+=1
        elapsed=prior_seconds+time.perf_counter()-start
        # best.pt is written first. If the process stops between the two
        # writes, last.pt still names the epoch whose best weights are on disk;
        # the other order let a resumed run end on older weights under a newer
        # best value.
        if best_state is not None and stale==0:
            torch.save({"state_dict":best_state,"config":json.loads(cfg.canonical_json()),"seed":seed,
                        "epoch":epoch+1,"emulator_gate_passed":True},best_path)
        torch.save({"state_dict":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                    "optimizer":opt.state_dict(),"epoch":epoch+1,"best":best,"stale":stale,"logs":logs,
                    "elapsed_seconds":elapsed,"config_sha256":cfg.sha256(),"seed":seed,"run_kind":run_kind,
                    "data_sha256":data_sha256,"split_manifest":split_manifest},last_path)
        progress={"epoch":epoch+1,"epochs":int(epochs),"train_total":row["train"].get("total"),
                  "validation_total":val_loss,"best_validation_total":best,"elapsed_seconds":elapsed,
                  "eta_seconds":(int(epochs)-epoch-1)*elapsed/max(epoch+1-start_epoch,1),
                  "wall_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"checkpoint":str(last_path)}
        with open(out/"progress.jsonl","a",encoding="utf-8") as stream:
            stream.write(json.dumps(progress)+"\n")
        print(f"[radiant] epoch {epoch+1}/{int(epochs)} train={progress['train_total']:.4f} "
              f"validation={val_loss:.4f} elapsed={elapsed:.0f}s eta={progress['eta_seconds']:.0f}s",flush=True)
        if stale>=patience: break
    if best_state is not None: model.load_state_dict(best_state)
    decoders_unchanged = _decoder_state_sha256(decoder)==decoder_hashes
    if run_kind == "real" and not decoders_unchanged:
        raise RuntimeError("optical decoder weights changed during training; the R0 gate no longer describes them")
    (out/"training_log.json").write_text(json.dumps(logs,indent=2))
    try:
        import resource
        peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        peak_memory_bytes = peak_rss if sys.platform == "darwin" else peak_rss * 1024
    except (ImportError, OSError, AttributeError):
        peak_memory_bytes = None
    manifest={"model_version":cfg.model_version,"run_kind":run_kind,"git_sha":git_provenance["git_sha"],
      "working_tree_dirty":git_provenance["working_tree_dirty"],
      "git_status_sha256":git_provenance["git_status_sha256"],
      "git_diff_sha256":git_provenance["git_diff_sha256"],
      "git_untracked_files":git_provenance["git_untracked_files"],
      "source_sha256":_source_hashes(),"config":json.loads(cfg.canonical_json()),"config_sha256":cfg.sha256(),
      "seed":seed,"data_sha256":data_sha256,"split_manifest":split_manifest,
      "learning_rate":float(lr),"patience":int(patience),"epoch_limit":int(epochs),
      "command_line":list(sys.argv),"input_paths":dict(input_paths or {}),
      "thread_count":int(torch.get_num_threads()),"peak_memory_bytes":peak_memory_bytes,
      "owner_authorized":bool(owner_authorized),"device":"cpu","torch":torch.__version__,
      "numpy":np.__version__,"python":platform.python_version(),"parameter_count":model.parameter_count(),
      "optical_decoder_state_sha256":decoder_hashes,"optical_decoder_unchanged":bool(decoders_unchanged),
      "resumed_from_epoch":start_epoch,"epochs_completed":len(logs),"best_validation_total":best,
      "wall_seconds":time.perf_counter()-start+prior_seconds,"output_dir":str(out),
      "claim_boundary":"synthetic-only" if run_kind=="synthetic" else "unvalidated real-data reconstruction; no stress claim"}
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2))
    return {"manifest":manifest,"log":logs,"best_validation_total":best}
