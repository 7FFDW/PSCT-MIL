import argparse
import json
import os
import sys
import tempfile
from itertools import count
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

import survival_data as data
from model import PSCTMILSurvival, cox_ph_loss, psct_mil_loss


def prepare_output_dir(output_dir, *, resume):
    """Reserve one directory for the whole run, even with concurrent fresh launches."""
    requested = Path(output_dir)
    selected = requested
    if resume:
        if not requested.is_dir():
            raise FileNotFoundError(f"--resume requires an existing run directory: {requested}")
    else:
        try:
            requested.mkdir(parents=True)
        except FileExistsError:
            if not requested.is_dir():
                raise
            # Exclusive mkdir avoids a race between choosing a name and claiming it.
            for number in count(1):
                selected = requested / f"run_{number:03d}"
                try:
                    selected.mkdir()
                except FileExistsError:
                    continue
                break
    print(f"Output directory: {selected.resolve()}", flush=True)
    return str(selected)


def save_checkpoint(state, checkpoint):
    """Keep the last valid model if writing a better one fails."""
    with tempfile.TemporaryDirectory(dir=Path(checkpoint).parent) as tmp:
        staged = Path(tmp) / "model.pth"
        torch.save({k: v.detach().cpu() for k, v in state.items()}, staged)
        os.replace(staged, checkpoint)


def get_args(argv=None):
    p = argparse.ArgumentParser(description="PSCT-MIL five-fold survival training")
    p.add_argument("--feat-dir", default="data/TCGA/BRCA/uni2_h")
    p.add_argument("--csv-dir", default="data/splits/BRCA")
    p.add_argument("--survival-csv", default="data/clinical/BRCA.csv")
    p.add_argument("--gene-expression", default="data/gene/BRCA.csv")
    p.add_argument("--pathway-map", default="data/gene/kegg_pathway_gene_map.csv")
    p.add_argument("--missing-pathway", choices=("drop", "error"), default="drop",
                   help="Drop and report patients without gene expression before training, or fail immediately")
    p.add_argument("--strict-patient-split", action="store_true",
                   help="Fail immediately if raw split CSVs contain patient overlap across train/val/test")
    p.add_argument("--output-dir", default="runs/BRCA",
                   help="Fresh runs use a numbered subdirectory if this directory exists")
    p.add_argument("--fold-list", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--device-ids", default="0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--patience", type=int, default=14)
    p.add_argument("--min-epoch-select", type=int, default=5,
                   help="Minimum epoch before early-stopping/checkpoint selection starts")
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--pathway-lr", type=float, default=8e-4)
    p.add_argument("--wsi-lr", type=float, default=2e-4)
    p.add_argument("--gate-lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=2e-2)
    p.add_argument("--pathway-wd", type=float, default=0.50)
    p.add_argument("--wsi-wd", type=float, default=0.15)
    p.add_argument("--ema-decay", type=float, default=0.80,
                   help="Exponential moving average decay for model weights (0 disables EMA)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-event-per-batch", type=int, default=8,
                   help="Number of observed-event slides per balanced batch (0 uses batch_size // 4)")
    p.add_argument("--max-instances", type=int, default=1024)
    p.add_argument("--val-fast-instances", type=int, default=2048,
                   help="Subsampled patch count for fast per-epoch val selection (0 uses full slides)")
    p.add_argument("--eval-max-instances", type=int, default=0,
                   help="Max patches per slide during final val/test evaluation; 0 evaluates full slides")
    p.add_argument("--cache-features", choices=("none", "fp16", "bf16", "fp32"), default="none",
                   help="Optional in-RAM feature cache shared across folds to avoid repeated disk I/O")
    p.add_argument("--nvme-cache-dir", default="",
                   help="Optional directory with pre-packed fp16 memmap cache (brca_uni2_fp16.bin + index.json)")
    p.add_argument("--input-dim", type=int, default=1536,
                   help="Patch feature width; UNI v2 features use 1536")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--pathway-hidden-dim", type=int, default=128)
    p.add_argument("--num-prototypes", type=int, default=16)
    p.add_argument("--adapter-rank", type=int, default=32)
    p.add_argument("--ppa-scale", type=float, default=0.50)
    p.add_argument("--use-dustbin", dest="use_dustbin", action="store_true")
    p.add_argument("--no-dustbin", dest="use_dustbin", action="store_false")
    p.add_argument("--dustbin-offset-init", type=float, default=-1.5)
    p.add_argument("--transport-temperature", type=float, default=0.35)
    p.add_argument("--transport-iters", type=int, default=6)
    p.add_argument("--marginal-step", type=float, default=0.50)
    p.add_argument("--marginal-relax", type=float, default=0.20)
    p.add_argument("--direction-temperature", type=float, default=0.15)
    p.add_argument("--direction-init", type=float, default=0.0,
                   help="Initial logit of adaptive graph direction strength")
    p.add_argument("--dropout", type=float, default=0.40)
    p.add_argument("--gene-dropout", type=float, default=0.30)
    p.add_argument("--patch-dropout", type=float, default=0.40)
    p.add_argument("--morph-init", type=float, default=-0.5)
    p.add_argument("--unsigned-pathway-mean", action="store_true",
                   help="Use legacy unsigned KEGG gene average instead of signed KEGG-masked aggregation")
    p.add_argument("--lambda-rank", type=float, default=0.5)
    p.add_argument("--lambda-transport", type=float, default=0.05)
    p.add_argument("--lambda-mass", type=float, default=0.05)
    p.add_argument("--lambda-entropy", type=float, default=0.0)
    p.add_argument("--lambda-diversity", type=float, default=0.01)
    p.add_argument("--lambda-dag", type=float, default=1e-3)
    p.add_argument("--lambda-graph-sparse", type=float, default=1e-4)
    p.add_argument("--resume", action="store_true",
                   help="Reuse existing fold checkpoint in --output-dir instead of training fresh")
    p.add_argument("--overwrite", action="store_true",
                   help="Deprecated alias for a fresh run. Previous runs are preserved.")
    p.add_argument("--test", dest="test", action="store_true")
    p.add_argument("--no-test", dest="test", action="store_false")
    p.add_argument("--plot-km", dest="plot_km", action="store_true",
                   help="Draw leakage-free patient-level Kaplan-Meier curves after testing")
    p.add_argument("--no-plot-km", dest="plot_km", action="store_false")
    p.add_argument("--km-risk-cutoff", choices=("train_median", "val_median", "fold_median"),
                   default="train_median",
                   help="Risk-group cutoff; train_median (default) uses each fold's training-set "
                        "patient median (zero test/val leakage); val_median uses validation median; "
                        "fold_median is legacy test-fold median")
    p.add_argument("--km-xlabel", default="Survival Time (Days)")
    p.add_argument("--km-dpi", type=int, default=600)
    p.add_argument("--auc-num-times", type=int, default=20,
                   help="Number of time points used for Average time-dependent AUC")
    p.add_argument("--auc-min-quantile", type=float, default=0.10)
    p.add_argument("--auc-max-quantile", type=float, default=0.90)
    p.add_argument("--auc-times", type=float, nargs="*", default=None,
                   help="Optional explicit AUC evaluation times in survival-time units")
    p.set_defaults(test=True, require_pathway=True, plot_km=True, use_dustbin=True)
    args = p.parse_args(argv)
    if args.overwrite and args.resume:
        raise ValueError("Cannot specify both --overwrite and --resume")
    if len(set(args.fold_list)) != len(args.fold_list):
        p.error("--fold-list cannot contain duplicate folds")
    required = [args.feat_dir, args.csv_dir, args.survival_csv, args.gene_expression, args.pathway_map]
    missing = [x for x in required if not os.path.exists(x)]
    if missing:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(missing))
    return args


class DirectBatchLoader:
    """Zero-overhead deterministic batch loader preserving exact RNG sequence."""

    def __init__(self, dataset, batch_sampler):
        self.dataset = dataset
        self.batch_sampler = batch_sampler

    def __len__(self):
        return len(self.batch_sampler)

    def __iter__(self):
        for indices in self.batch_sampler:
            yield [self.dataset[i] for i in indices]


def make_model(args, pathway_dim, device, pathway_mask=None, **overrides):
    mask_t = None
    if pathway_mask is not None:
        mask_t = torch.as_tensor(pathway_mask, dtype=torch.float32, device=device)
    kwargs = dict(
        input_dim=args.input_dim,
        pathway_dim=pathway_dim,
        pathway_mask=mask_t,
        hidden_dim=args.hidden_dim,
        pathway_hidden_dim=args.pathway_hidden_dim,
        num_prototypes=args.num_prototypes,
        adapter_rank=getattr(args, "adapter_rank", 32),
        ppa_scale=getattr(args, "ppa_scale", 0.50),
        use_dustbin=getattr(args, "use_dustbin", True),
        dustbin_offset_init=getattr(args, "dustbin_offset_init", -1.5),
        transport_temperature=args.transport_temperature,
        transport_iters=args.transport_iters,
        marginal_step=args.marginal_step,
        marginal_relax=getattr(args, "marginal_relax", 0.20),
        direction_temperature=args.direction_temperature,
        direction_init=args.direction_init,
        dropout=args.dropout,
        gene_dropout=getattr(args, "gene_dropout", 0.30),
        patch_dropout=getattr(args, "patch_dropout", 0.40),
        morph_init=getattr(args, "morph_init", -0.5),
        unsigned_pathway_mean=getattr(args, "unsigned_pathway_mean", False),
    )
    kwargs.update(overrides)
    return PSCTMILSurvival(**kwargs).to(device)


def build_optimizer_and_scheduler(model, args):
    pw_wd = getattr(args, "pathway_wd", args.weight_decay)
    wsi_wd = getattr(args, "wsi_wd", args.weight_decay)
    pw_lr = getattr(args, "pathway_lr", args.lr)
    wsi_lr = getattr(args, "wsi_lr", args.lr)
    gate_lr = getattr(args, "gate_lr", args.lr * 5.0)
    pw_params, wsi_params, no_decay_params, other_params = [], [], [], []
    gate_names = {"graph_direction_logit", "graph_res_scale", "flow_attn_weight", "morph_mix_logit", "dustbin_offset"}
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "pathway_gene_weight" in pname:
            pw_params.append(param)
        elif "instance_encoder" in pname:
            wsi_params.append(param)
        elif pname in gate_names:
            no_decay_params.append(param)
        else:
            other_params.append(param)
    groups = []
    if pw_params:
        groups.append({"params": pw_params, "weight_decay": pw_wd, "lr": pw_lr})
    if wsi_params:
        groups.append({"params": wsi_params, "weight_decay": wsi_wd, "lr": wsi_lr})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0, "lr": gate_lr})
    if other_params:
        groups.append({"params": other_params, "weight_decay": args.weight_decay, "lr": args.lr})
    optimizer = torch.optim.AdamW(groups)
    total_epochs = max(1, int(args.epochs))

    def _cosine_factor(ep):
        progress = float(min(ep, total_epochs)) / float(total_epochs)
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _cosine_factor)
    return optimizer, scheduler


def sample_bag(x, maximum, training):
    if maximum <= 0 or len(x) <= maximum:
        return x
    index = (torch.randperm(len(x))[:maximum] if training else
             torch.linspace(0, len(x) - 1, maximum).long())
    return x[index]


def sample_fixed_bag(x, maximum, training):
    """Sample a slide bag to exact [maximum, D] for vectorized 3D batching."""
    n = len(x)
    if maximum <= 0 or n == maximum:
        return x
    if training:
        idx = torch.randint(0, n, (maximum,))
    else:
        idx = torch.linspace(0, n - 1, maximum).long()
    return x[idx]


def load_nvme_memmap_cache(nvme_cache_dir):
    """Load pre-packed fp16 memmap slide features (*.bin + *_index.json) into RAM if available."""
    if not nvme_cache_dir:
        return None
    idx_candidates = sorted(
        f for f in os.listdir(nvme_cache_dir) if f.endswith("_index.json")
    ) if os.path.isdir(nvme_cache_dir) else []
    if not idx_candidates:
        raise FileNotFoundError(f"NVMe cache *_index.json not found under {nvme_cache_dir}")
    idx_path = os.path.join(nvme_cache_dir, idx_candidates[0])
    bin_path = idx_path[: -len("_index.json")] + ".bin"
    if not os.path.isfile(bin_path):
        raise FileNotFoundError(f"NVMe cache binary not found: {bin_path}")
    with open(idx_path, "r", encoding="utf-8") as handle:
        meta = json.load(handle)
    mm = np.memmap(bin_path, dtype=np.float16, mode="r", shape=(meta["total_rows"], meta["dim"]))
    ram_buf = torch.from_numpy(np.array(mm, copy=True))
    cache = {sid: ram_buf[off: off + n] for sid, (off, n, _d) in meta["slides"].items()}
    print(f"Loaded {len(cache)} slides from NVMe fp16 cache ({nvme_cache_dir})")
    return cache


def forward_batch(model, batch, args, device, training):
    max_inst = args.max_instances if training else getattr(args, "eval_max_instances", 0)
    risks, times, events, aux = [], [], [], []
    for x, pathway, _, time, event, _ in batch:
        if x.ndim != 2 or x.shape[1] != args.input_dim:
            raise ValueError(f"Feature shape {tuple(x.shape)} does not match --input-dim {args.input_dim}; "
                             f"expected [N, {args.input_dim}]. Check --feat-dir and --input-dim.")
        x = sample_bag(x, max_inst, training).to(device, non_blocking=True)
        risk, item_aux = model(x, pathway.to(device, non_blocking=True), return_aux=True, compute_intervention=False)
        risks.append(risk)
        times.append(time.view(1).to(device))
        events.append(event.view(1).to(device))
        aux.append(item_aux)
    return torch.cat(risks), torch.cat(times), torch.cat(events), aux


def loss_kwargs(args):
    names = ["lambda_rank", "lambda_transport", "lambda_mass", "lambda_entropy", "lambda_diversity",
             "lambda_dag", "lambda_graph_sparse"]
    return {name: getattr(args, name) for name in names}


def load_state_dict_safe(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def train_epoch(fold, epoch, model, loader, optimizer, args, device):
    model.train()
    losses, times, risks, events, gates = [], [], [], [], []
    use_batched = int(args.max_instances) > 0 and hasattr(model, "forward_batched")
    bar = tqdm(loader, desc=f"PSCT Fold {fold} | Epoch {epoch+1}/{args.epochs}", unit="batch", dynamic_ncols=True)
    for batch in bar:
        optimizer.zero_grad(set_to_none=True)
        if use_batched:
            xs = []
            mols, ts, es = [], [], []
            for x, mol, _, t_val, e_val, _ in batch:
                if x.ndim != 2 or x.shape[1] != args.input_dim:
                    raise ValueError(f"Feature shape {tuple(x.shape)} does not match --input-dim {args.input_dim}")
                xs.append(sample_fixed_bag(x, args.max_instances, True))
                mols.append(mol)
                ts.append(t_val.view(1))
                es.append(e_val.view(1))
            x_b = torch.stack(xs, dim=0).to(device, non_blocking=True)
            mol_b = torch.stack(mols, dim=0).to(device, non_blocking=True)
            time = torch.cat(ts).to(device, non_blocking=True)
            event = torch.cat(es).to(device, non_blocking=True)
            risk, aux = model.forward_batched(x_b, mol_b, return_aux=True)
            loss, stats = psct_mil_loss(risk, time, event, aux, **loss_kwargs(args))
            gate_val = float(aux["graph_direction_gate"].detach())
        else:
            risk, time, event, aux = forward_batch(model, batch, args, device, True)
            loss, stats = psct_mil_loss(risk, time, event, aux, **loss_kwargs(args))
            gate_val = float(np.mean([float(x["graph_direction_gate"].detach()) for x in aux]))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss: {stats}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        times += time.detach().cpu().tolist()
        risks += risk.detach().cpu().tolist()
        events += event.detach().cpu().tolist()
        gates.append(gate_val)
        bar.set_postfix(loss=f"{np.mean(losses):.4f}", rank=f"{stats['rank']:.3f}",
                        active=f"{stats['active_fraction']:.2f}", direction=f"{np.mean(gates):.3f}")
    return float(np.mean(losses)), data._concordance(times, risks, events)


@torch.no_grad()
def evaluate_fast_val(model, val_records, val_bags_gpu, val_mols_gpu, state_override=None):
    """Fast batched validation C-index for per-epoch checkpoint selection."""
    orig = None
    if state_override is not None:
        orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(state_override)
    model.eval()
    risks = []
    for start in range(0, len(val_records), 64):
        rk = model.forward_batched(
            val_bags_gpu[start: start + 64],
            val_mols_gpu[start: start + 64],
            return_aux=False,
        )
        risks.extend(rk.cpu().tolist())
    if orig is not None:
        model.load_state_dict(orig)
    pids = [r["patient_id"] for r in val_records]
    times = [r["time"] for r in val_records]
    events = [r["event"] for r in val_records]
    _, pt, pe, pr = data.aggregate_patient_predictions(pids, times, events, risks)
    loss = float(cox_ph_loss(
        torch.tensor(pr, dtype=torch.float32),
        torch.tensor(pt, dtype=torch.float32),
        torch.tensor(pe, dtype=torch.float32),
    ))
    return loss, data._concordance(pt, pr, pe)


@torch.no_grad()
def evaluate(fold, model, loader, args, device, name, return_predictions=False):
    model.eval()
    times, risks, events, active, gates, slide_ids = [], [], [], [], [], []
    slide_to_patient = {}
    if hasattr(loader, "dataset") and hasattr(loader.dataset, "records"):
        slide_to_patient = {str(r["slide_id"]): str(r["patient_id"]) for r in loader.dataset.records}

    bar = tqdm(loader, desc=f"PSCT Fold {fold} | {name}", unit="batch", dynamic_ncols=True)
    for batch in bar:
        slide_ids += [str(item[-1]) for item in batch]
        risk, time, event, aux = forward_batch(model, batch, args, device, False)
        times += time.cpu().tolist()
        risks += risk.cpu().tolist()
        events += event.cpu().tolist()
        active += [float((x["prototype_mass"] > 1e-8).float().mean()) for x in aux]
        gates += [float(x["graph_direction_gate"]) for x in aux]
        bar.set_postfix(samples=len(risks), active=f"{np.mean(active):.2f}",
                        direction=f"{np.mean(gates):.3f}")

    patient_ids = [slide_to_patient.get(sid, data._patient_id(sid)) for sid in slide_ids]
    uniq_pids, pat_times, pat_events, pat_risks = data.aggregate_patient_predictions(
        patient_ids, times, events, risks
    )
    t_pat = torch.as_tensor(pat_times, dtype=torch.float32)
    r_pat = torch.as_tensor(pat_risks, dtype=torch.float32)
    e_pat = torch.as_tensor(pat_events, dtype=torch.float32)
    loss = float(cox_ph_loss(r_pat, t_pat, e_pat))
    cidx = data._concordance(pat_times, pat_risks, pat_events)
    extra = ""
    if len(uniq_pids) != len(slide_ids):
        slide_cidx = data._concordance(times, risks, events)
        extra = f" (patients={len(uniq_pids)}/{len(slide_ids)} slides, slide C-index={slide_cidx:.4f})"
    print(f"PSCT Fold {fold} {name}: patient Cox={loss:.4f}, patient C-index={cidx:.4f}{extra}, "
          f"risk std={np.std(pat_risks):.4f}, active={np.mean(active):.3f}, "
          f"direction={np.mean(gates):.3f}")
    if return_predictions:
        predictions = [
            {
                "fold": fold, "slide_id": slide_id,
                "patient_id": patient_id,
                "survival_time_days": float(time), "event": int(event),
                "censorship": 1 - int(event), "predicted_risk": float(risk),
            }
            for slide_id, patient_id, time, event, risk
            in zip(slide_ids, patient_ids, times, events, risks)
        ]
        return loss, cidx, float(np.mean(gates)), predictions
    return loss, cidx, float(np.mean(gates))


def _patient_level_survival_records(records):
    """Collapse multiple slides from the same patient for censoring estimation."""
    frame = pd.DataFrame(records)
    if frame.empty:
        raise ValueError("Training survival records are empty")
    consistency = frame.groupby("patient_id").agg(
        time_nunique=("time", "nunique"),
        event_nunique=("event", "nunique"),
    )
    if (consistency[["time_nunique", "event_nunique"]] > 1).any().any():
        raise ValueError("Inconsistent survival labels were found among training slides")
    return frame.groupby("patient_id", as_index=False).agg(
        time=("time", "first"),
        event=("event", "first"),
    )


def _patient_level_auc_predictions(predictions):
    """Aggregate slide risks before computing patient-level survival metrics."""
    frame = pd.DataFrame(predictions)
    if frame.empty:
        raise ValueError("Test predictions are empty")
    consistency = frame.groupby("patient_id").agg(
        time_nunique=("survival_time_days", "nunique"),
        event_nunique=("event", "nunique"),
    )
    if (consistency[["time_nunique", "event_nunique"]] > 1).any().any():
        raise ValueError("Inconsistent survival labels were found among test slides")
    return frame.groupby("patient_id", as_index=False).agg(
        time=("survival_time_days", "first"),
        event=("event", "first"),
        risk=("predicted_risk", "mean"),
    )


def _censoring_km(train_times, train_events):
    """Kaplan-Meier estimate of the training-fold censoring distribution G(t) = P(C > t)."""
    train_times = np.asarray(train_times, dtype=float)
    train_events = np.asarray(train_events, dtype=int)
    unique_times = np.unique(train_times)
    survival_after = []
    survival = 1.0
    at_risk = len(train_times)
    for time in unique_times:
        at_time = train_times == time
        censored = int(np.sum(at_time & (train_events == 0)))
        if at_risk > 0:
            survival *= 1.0 - censored / at_risk
        survival_after.append(survival)
        at_risk -= int(np.sum(at_time))
    return unique_times, np.asarray(survival_after, dtype=float)


def _censoring_survival_left(query_times, km_times, km_survival):
    """Return G(t-) so censoring ties at an event time do not bias IPCW."""
    query_times = np.asarray(query_times, dtype=float)
    indices = np.searchsorted(km_times, query_times, side="left") - 1
    values = np.ones_like(query_times, dtype=float)
    valid = indices >= 0
    values[valid] = km_survival[indices[valid]]
    return values


def _censoring_survival_right(query_times, km_times, km_survival):
    """Return G(t) to verify evaluation time t lies within censoring support."""
    query_times = np.asarray(query_times, dtype=float)
    indices = np.searchsorted(km_times, query_times, side="right") - 1
    values = np.ones_like(query_times, dtype=float)
    valid = indices >= 0
    values[valid] = km_survival[indices[valid]]
    return values


def compute_time_dependent_auc(fold, train_records, test_predictions, args):
    """Compute IPCW cumulative/dynamic AUC and its average across valid times."""
    train = _patient_level_survival_records(train_records)
    test = _patient_level_auc_predictions(test_predictions)
    train_times = train["time"].to_numpy(dtype=float)
    train_events = train["event"].to_numpy(dtype=int)
    test_times = test["time"].to_numpy(dtype=float)
    test_events = test["event"].to_numpy(dtype=int)
    test_risks = test["risk"].to_numpy(dtype=float)

    if not np.isfinite(test_risks).all():
        print(f"PSCT Fold {fold} AUC: non-finite predicted risks; returning NaN")
        return float("nan"), []

    if args.auc_times:
        evaluation_times = np.asarray(args.auc_times, dtype=float)
    else:
        if not 0 <= args.auc_min_quantile < args.auc_max_quantile <= 1:
            raise ValueError("AUC quantiles must satisfy 0 <= min < max <= 1")
        observed_train_times = train_times[train_events == 1]
        if observed_train_times.size == 0:
            print(f"PSCT Fold {fold} AUC: no observed training events; returning NaN")
            return float("nan"), []
        quantiles = np.linspace(
            args.auc_min_quantile, args.auc_max_quantile,
            max(1, int(args.auc_num_times)),
        )
        evaluation_times = np.quantile(observed_train_times, quantiles)

    evaluation_times = np.unique(
        evaluation_times[np.isfinite(evaluation_times) & (evaluation_times > 0)]
    )
    km_times, km_survival = _censoring_km(train_times, train_events)
    rows = []
    for time in evaluation_times:
        if float(_censoring_survival_right(np.array([time]), km_times, km_survival)[0]) <= 1e-8:
            continue
        case_mask = (test_times <= time) & (test_events == 1)
        control_mask = test_times > time
        n_cases, n_controls = int(case_mask.sum()), int(control_mask.sum())
        if n_cases == 0 or n_controls == 0:
            continue
        censoring_survival = _censoring_survival_left(
            test_times[case_mask], km_times, km_survival
        )
        valid_cases = censoring_survival > 1e-8
        if not valid_cases.any():
            continue
        case_risks = test_risks[case_mask][valid_cases]
        case_weights = 1.0 / censoring_survival[valid_cases]
        control_risks = test_risks[control_mask]
        comparisons = (
            (case_risks[:, None] > control_risks[None, :]).astype(float)
            + 0.5 * (case_risks[:, None] == control_risks[None, :])
        )
        auc = float(
            np.sum(case_weights[:, None] * comparisons)
            / (np.sum(case_weights) * len(control_risks))
        )
        rows.append({
            "fold": fold,
            "time": float(time),
            "auc": auc,
            "cases": int(valid_cases.sum()),
            "controls": n_controls,
        })

    average_auc = float(np.mean([row["auc"] for row in rows])) if rows else float("nan")
    print(
        f"PSCT Fold {fold} Test time-dependent AUC: "
        f"Average AUC={average_auc:.4f} over {len(rows)} valid time points"
    )
    return average_auc, rows


def _patient_level_oof_predictions(predictions, cutoff_strategy, fold_cutoffs=None):
    """Aggregate slides to patients and assign risk groups using leakage-free cutoffs."""
    rows = [row for fold_rows in predictions.values() for row in fold_rows]
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No test predictions are available for KM analysis")

    required = {
        "fold", "patient_id", "survival_time_days", "event", "predicted_risk"
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise KeyError("KM analysis is missing prediction fields: " + ", ".join(missing))

    # Multiple slides from one patient are not independent observations.
    consistency = frame.groupby(["fold", "patient_id"]).agg(
        time_nunique=("survival_time_days", "nunique"),
        event_nunique=("event", "nunique"),
    )
    if (consistency[["time_nunique", "event_nunique"]] > 1).any().any():
        raise ValueError("Inconsistent survival labels were found among slides from one patient")

    patients = frame.groupby(["fold", "patient_id"], as_index=False).agg(
        survival_time_days=("survival_time_days", "first"),
        event=("event", "first"),
        predicted_risk=("predicted_risk", "mean"),
        slide_count=("slide_id", "nunique"),
    )
    repeated = patients.groupby("patient_id")["fold"].nunique()
    repeated = repeated[repeated > 1]
    if not repeated.empty:
        raise ValueError(
            f"{len(repeated)} patient(s) occur in multiple test folds; "
            "patient-level OOF KM analysis would be invalid"
        )

    if cutoff_strategy in ("train_median", "val_median"):
        if not fold_cutoffs:
            raise ValueError(
                f"cutoff_strategy='{cutoff_strategy}' requires precomputed per-fold "
                "non-test cutoffs (fold_cutoffs)."
            )
        missing_folds = [int(f) for f in sorted(patients["fold"].unique()) if int(f) not in fold_cutoffs]
        if missing_folds:
            raise KeyError(f"Missing {cutoff_strategy} cutoff for fold(s): {missing_folds}")
        patients["risk_cutoff"] = patients["fold"].map(lambda f: float(fold_cutoffs[int(f)]))
    elif cutoff_strategy == "fold_median":
        print(
            "WARNING: --km-risk-cutoff=fold_median uses the test-fold median risk; "
            "prefer train_median for strict zero-leakage evaluation."
        )
        patients["risk_cutoff"] = patients.groupby("fold")["predicted_risk"].transform("median")
    else:
        raise ValueError(f"Unsupported km_risk_cutoff strategy: {cutoff_strategy}")

    patients["risk_group"] = np.where(
        patients["predicted_risk"] > patients["risk_cutoff"], "High risk", "Low risk"
    )
    return patients


def _render_km_figure(
    subset_patients, title_text, stem_prefix, output_dir, args,
    stratified_by_fold=False, analysis_name="", fold_label=None, cutoff_value=float("nan"),
):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.statistics import logrank_test

    colors = {"High risk": "#D55E00", "Low risk": "#0072B2"}
    high = subset_patients[subset_patients["risk_group"] == "High risk"].copy()
    low = subset_patients[subset_patients["risk_group"] == "Low risk"].copy()
    if high.empty or low.empty:
        print(f"Warning: {title_text} has an empty risk group (high={len(high)}, low={len(low)}); skipping plot.")
        return {
            "analysis": analysis_name,
            "fold": fold_label,
            "cutoff_strategy": args.km_risk_cutoff,
            "risk_cutoff": cutoff_value,
            "n_patients": int(len(subset_patients)),
            "n_events": int(subset_patients["event"].sum()),
            "n_high_risk": int(len(high)),
            "n_low_risk": int(len(low)),
            "logrank_statistic": float("nan"),
            "logrank_p": float("nan"),
            "hazard_ratio_high_vs_low": float("nan"),
            "hr_95ci_lower": float("nan"),
            "hr_95ci_upper": float("nan"),
            "cox_p": float("nan"),
            "cox_model": "Empty risk group",
            "cox_error": f"high={len(high)}, low={len(low)}",
            "figure_png": "",
            "figure_pdf": "",
            "figure_svg": "",
            "figure_tiff": "",
        }, []

    logrank = logrank_test(
        high["survival_time_days"], low["survival_time_days"],
        event_observed_A=high["event"], event_observed_B=low["event"],
    )

    cox_cols = ["survival_time_days", "event", "risk_group"] + (["fold"] if stratified_by_fold else [])
    cox_data = subset_patients[cox_cols].copy()
    cox_data["risk_group"] = (cox_data["risk_group"] == "High risk").astype(int)
    cox_model = "Fold-stratified Cox PH" if stratified_by_fold else "Within-fold Cox PH"
    cox_error = ""
    try:
        cph = CoxPHFitter(penalizer=1e-8)
        if stratified_by_fold:
            cph.fit(
                cox_data, duration_col="survival_time_days", event_col="event",
                strata=["fold"], formula="risk_group",
            )
        else:
            cph.fit(
                cox_data, duration_col="survival_time_days", event_col="event",
                formula="risk_group",
            )
        cox_row = cph.summary.loc["risk_group"]
        hazard_ratio = float(cox_row["exp(coef)"])
        hr_ci_lower = float(cox_row["exp(coef) lower 95%"])
        hr_ci_upper = float(cox_row["exp(coef) upper 95%"])
        cox_p = float(cox_row["p"])
    except Exception as error:
        hazard_ratio = hr_ci_lower = hr_ci_upper = cox_p = float("nan")
        cox_model = "Not estimable"
        cox_error = str(error)
        print(f"Warning: {title_text} Cox HR could not be estimated:", error)

    fig = plt.figure(figsize=(7.25, 6.1), facecolor="white")
    grid = fig.add_gridspec(2, 1, height_ratios=(4.8, 1.05), hspace=0.035)
    ax = fig.add_subplot(grid[0])
    risk_ax = fig.add_subplot(grid[1], sharex=ax)

    km_high = KaplanMeierFitter(alpha=0.05, label="High risk")
    km_low = KaplanMeierFitter(alpha=0.05, label="Low risk")
    km_high.fit(high["survival_time_days"], high["event"])
    km_low.fit(low["survival_time_days"], low["event"])
    km_high.plot_survival_function(
        ax=ax, color=colors["High risk"], linewidth=2.15, ci_show=True,
        ci_alpha=0.14, show_censors=True,
        censor_styles={"marker": "|", "ms": 7, "mew": 1.25},
    )
    km_low.plot_survival_function(
        ax=ax, color=colors["Low risk"], linewidth=2.15, ci_show=True,
        ci_alpha=0.14, show_censors=True,
        censor_styles={"marker": "|", "ms": 7, "mew": 1.25},
    )

    max_time = float(subset_patients["survival_time_days"].max())
    x_upper = max(1.0, max_time * 1.025)
    ax.set_xlim(0.0, x_upper)
    ax.set_ylim(0.0, 1.03)
    ax.set_ylabel("Survival probability", labelpad=8)
    ax.set_xlabel("")
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.xaxis.set_major_locator(
        MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10], integer=True)
    )
    ax.tick_params(
        axis="both", which="major", direction="out", length=4.0,
        width=0.85, color="#333333"
    )
    ax.tick_params(axis="x", labelbottom=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.grid(False)
    ax.text(
        0.0, 1.045, title_text, transform=ax.transAxes,
        fontsize=12, fontweight="semibold", ha="left", va="bottom"
    )

    legend_handles = [
        Line2D([0], [0], color=colors["High risk"], lw=2.15, label=f"High risk (n={len(high)})"),
        Line2D([0], [0], color=colors["Low risk"], lw=2.15, label=f"Low risk (n={len(low)})"),
    ]
    legend = ax.legend(
        handles=legend_handles, title="Risk group", loc="upper right",
        frameon=False, handlelength=2.4, handletextpad=0.65, borderaxespad=0.4
    )
    legend._legend_box.align = "left"
    legend.get_title().set_fontsize(9.5)
    legend.get_title().set_fontweight("semibold")

    p_text = (
        "<0.001" if float(logrank.p_value) < 0.001
        else f"= {float(logrank.p_value):.3f}"
    )
    if np.isfinite(hazard_ratio):
        hr_text = f"HR = {hazard_ratio:.2f} (95% CI, {hr_ci_lower:.2f}-{hr_ci_upper:.2f})"
    else:
        hr_text = "HR not estimable"
    ax.text(
        0.49, 0.61, f"Log-rank $p$ {p_text}\n{hr_text}",
        transform=ax.transAxes, fontsize=9.8,
        ha="left", va="center", linespacing=1.45,
        bbox={
            "boxstyle": "round,pad=0.38",
            "facecolor": "white",
            "edgecolor": "#D7D7D7",
            "linewidth": 0.8,
            "alpha": 0.94,
        },
    )

    fig.canvas.draw()
    tick_times = [
        float(value) for value in ax.get_xticks()
        if 0.0 <= float(value) <= x_upper
    ]
    if 0.0 not in tick_times:
        tick_times.insert(0, 0.0)
    risk_ax.set_xlim(0.0, x_upper)
    risk_ax.set_ylim(0.0, 1.0)
    risk_ax.set_xticks(tick_times)
    risk_ax.set_xlabel(args.km_xlabel, labelpad=8)
    risk_ax.set_yticks([])
    risk_ax.tick_params(
        axis="x", which="major", direction="out", length=4.0,
        width=0.85, pad=5, color="#333333"
    )
    for side in ("left", "right", "bottom"):
        risk_ax.spines[side].set_visible(False)
    risk_ax.spines["top"].set_visible(True)
    risk_ax.spines["top"].set_color("#BDBDBD")
    risk_ax.spines["top"].set_linewidth(0.7)

    label_x = -0.035
    risk_ax.text(label_x, 0.84, "Number at risk", transform=risk_ax.transAxes,
                 ha="right", va="center", fontsize=9.5, fontweight="semibold", clip_on=False)
    risk_ax.text(label_x, 0.51, "High risk", transform=risk_ax.transAxes,
                 ha="right", va="center", fontsize=9.3, color=colors["High risk"], clip_on=False)
    risk_ax.text(label_x, 0.17, "Low risk", transform=risk_ax.transAxes,
                 ha="right", va="center", fontsize=9.3, color=colors["Low risk"], clip_on=False)

    at_risk_rows = []
    for time_point in tick_times:
        high_count = int((high["survival_time_days"] >= time_point).sum())
        low_count = int((low["survival_time_days"] >= time_point).sum())
        risk_ax.text(time_point, 0.51, str(high_count), ha="center", va="center", fontsize=9.2, color="#3B3B3B")
        risk_ax.text(time_point, 0.17, str(low_count), ha="center", va="center", fontsize=9.2, color="#3B3B3B")
        at_risk_rows.append({
            "fold": fold_label,
            "time_days": time_point,
            "high_risk_at_risk": high_count,
            "low_risk_at_risk": low_count,
        })

    fig.subplots_adjust(left=0.17, right=0.975, top=0.92, bottom=0.12)
    png_path = os.path.join(output_dir, f"{stem_prefix}.png")
    pdf_path = os.path.join(output_dir, f"{stem_prefix}.pdf")
    svg_path = os.path.join(output_dir, f"{stem_prefix}.svg")
    tiff_path = os.path.join(output_dir, f"{stem_prefix}.tiff")
    save_options = {"bbox_inches": "tight", "facecolor": "white"}
    fig.savefig(png_path, dpi=args.km_dpi, **save_options)
    fig.savefig(pdf_path, **save_options)
    fig.savefig(svg_path, **save_options)
    fig.savefig(tiff_path, dpi=args.km_dpi, pil_kwargs={"compression": "tiff_lzw"}, **save_options)
    plt.close(fig)

    stat_row = {
        "analysis": analysis_name,
        "fold": fold_label,
        "cutoff_strategy": args.km_risk_cutoff,
        "risk_cutoff": cutoff_value,
        "n_patients": int(len(subset_patients)),
        "n_events": int(subset_patients["event"].sum()),
        "n_high_risk": int(len(high)),
        "n_low_risk": int(len(low)),
        "logrank_statistic": float(logrank.test_statistic),
        "logrank_p": float(logrank.p_value),
        "hazard_ratio_high_vs_low": hazard_ratio,
        "hr_95ci_lower": hr_ci_lower,
        "hr_95ci_upper": hr_ci_upper,
        "cox_p": cox_p,
        "cox_model": cox_model,
        "cox_error": cox_error,
        "figure_png": os.path.basename(png_path),
        "figure_pdf": os.path.basename(pdf_path),
        "figure_svg": os.path.basename(svg_path),
        "figure_tiff": os.path.basename(tiff_path),
    }
    print(
        f"PSCT-MIL {title_text} KM ({args.km_risk_cutoff}): log-rank p={float(logrank.p_value):.4g}, "
        f"HR={hazard_ratio:.3f} (95% CI {hr_ci_lower:.3f}-{hr_ci_upper:.3f})"
    )
    print(f"{title_text} KM curves saved to:", png_path, pdf_path, svg_path, tiff_path)
    return stat_row, at_risk_rows


def plot_km_analysis(predictions, output_dir, args, fold_cutoffs=None):
    """Draw publication-ready patient-level KM curves per fold and pooled OOF."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from lifelines import CoxPHFitter, KaplanMeierFitter  # noqa: F401
        from lifelines.statistics import logrank_test  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "KM analysis requires matplotlib and lifelines. "
            "Install them with: pip install matplotlib lifelines"
        ) from error

    patients = _patient_level_oof_predictions(predictions, args.km_risk_cutoff, fold_cutoffs=fold_cutoffs)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10.5,
        "axes.linewidth": 0.9,
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })

    statistics_rows, at_risk_rows = [], []
    unique_folds = sorted(patients["fold"].unique())
    for fold_value in unique_folds:
        fold = int(fold_value)
        fold_patients = patients[patients["fold"] == fold].copy()
        stat_row, fold_at_risk = _render_km_figure(
            fold_patients,
            title_text=f"Fold {fold}",
            stem_prefix=f"psct_mil_km_curve_fold_{fold}",
            output_dir=output_dir,
            args=args,
            stratified_by_fold=False,
            analysis_name=f"Fold {fold} patient-level test KM",
            fold_label=fold,
            cutoff_value=float(fold_patients["risk_cutoff"].iloc[0]),
        )
        statistics_rows.append(stat_row)
        at_risk_rows.extend(fold_at_risk)

    if len(unique_folds) > 1:
        oof_stat, oof_at_risk = _render_km_figure(
            patients,
            title_text=f"Pooled OOF ({len(unique_folds)}-fold)",
            stem_prefix="psct_mil_km_curve_oof",
            output_dir=output_dir,
            args=args,
            stratified_by_fold=True,
            analysis_name="Pooled patient-level OOF KM",
            fold_label="OOF",
            cutoff_value=float("nan"),
        )
        statistics_rows.append(oof_stat)
        at_risk_rows.extend(oof_at_risk)

    statistics = pd.DataFrame(statistics_rows)
    at_risk = pd.DataFrame(at_risk_rows)
    statistics_path = os.path.join(output_dir, "psct_mil_km_statistics.json")
    with open(statistics_path, "w", encoding="utf-8") as handle:
        json.dump(json.loads(statistics.to_json(orient="records")), handle, indent=2)
    return statistics, patients, at_risk


def save_test_results_excel(output_dir, results, predictions_by_fold,
                            km_statistics=None, km_patients=None,
                            km_at_risk=None,
                            time_dependent_auc=None):
    """Save fold metrics and sample-level test predictions to one Excel workbook."""
    try:
        import pandas as pd
        from openpyxl.styles import Alignment, Font, PatternFill
    except ImportError as exc:
        raise ImportError(
            "Excel export requires pandas and openpyxl. Install: pip install pandas openpyxl"
        ) from exc

    path = os.path.join(output_dir, "psct_mil_test_results.xlsx")
    summary = pd.DataFrame(results)
    numeric = [
        c for c in ("val_loss", "val_cindex", "test_loss", "test_cindex",
                    "test_average_auc", "direction_gate") if c in summary
    ]
    if not summary.empty and numeric:
        mean_row, std_row = {"fold": "Mean"}, {"fold": "Std (ddof=1)"}
        mean_row.update(summary[numeric].mean(numeric_only=True).to_dict())
        std_row.update({col: data.sample_std(summary[col].to_numpy(dtype=float)) for col in numeric})
        summary = pd.concat([summary, pd.DataFrame([mean_row, std_row])], ignore_index=True)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        for fold, predictions in predictions_by_fold.items():
            pd.DataFrame(predictions).to_excel(writer, sheet_name=f"Fold_{fold}_Test", index=False)
        if km_statistics is not None:
            km_statistics.to_excel(writer, sheet_name="KM_Statistics", index=False)
        if km_patients is not None:
            km_patients.to_excel(writer, sheet_name="KM_Patient_Data", index=False)
        if km_at_risk is not None:
            km_at_risk.to_excel(writer, sheet_name="KM_Number_at_Risk", index=False)
        if time_dependent_auc is not None and not time_dependent_auc.empty:
            time_dependent_auc.to_excel(
                writer, sheet_name="Time_Dependent_AUC", index=False)
        header_fill = PatternFill("solid", fgColor="1F4E78")
        header_font = Font(color="FFFFFF", bold=True)
        for worksheet in writer.book.worksheets:
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            for cell in worksheet[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center")
            for column_cells in worksheet.columns:
                values = ["" if cell.value is None else str(cell.value) for cell in column_cells]
                worksheet.column_dimensions[column_cells[0].column_letter].width = min(
                    max(max(map(len, values)) + 2, 10), 28
                )
            for row in worksheet.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value, float):
                        cell.number_format = "0.000000"
    print("Excel test results saved to:", path)
    return path


def filter_splits_by_pathway(splits, scores, *, fold, missing_pathway="drop", require_test=True):
    """Keep complete multimodal samples in their original splits before fitting statistics."""
    if missing_pathway not in ("drop", "error"):
        raise ValueError(f"Unknown missing-pathway policy: {missing_pathway}")
    available = set(scores.index)
    filtered = []
    missing_by_split = {}
    for name, records in zip(("train", "val", "test"), splits):
        missing = [record for record in records if record["patient_id"] not in available]
        missing_by_split[name] = sorted({record["patient_id"] for record in missing})
        kept = [record for record in records if record["patient_id"] in available]
        filtered.append(kept)
        if missing:
            action = "dropping" if missing_pathway == "drop" else "found"
            print(f"Fold {fold} {name}: {action} {len(missing)} slide(s) without gene expression "
                  f"for {len(missing_by_split[name])} patient(s): " + ", ".join(missing_by_split[name]))
        print(f"Fold {fold} {name}: gene-expression coverage {len(kept)}/{len(records)} slides")
    if missing_pathway == "error" and any(missing_by_split.values()):
        raise ValueError(f"Fold {fold}: missing gene expression: {missing_by_split}. "
                         "Provide the missing expression data or use --missing-pathway drop.")
    if missing_pathway == "error":
        filtered = list(splits)
    required = ("train", "val", "test") if require_test else ("train", "val")
    empty = [name for name, records in zip(("train", "val", "test"), filtered)
             if name in required and not records]
    if empty:
        raise ValueError(f"Fold {fold}: empty split(s) after matching gene expression: {empty}. "
                         "Check --gene-expression and patient IDs; no zero-filled replacement was made.")
    return tuple(filtered)


def validate_feature_dimensions(records, feat_dir, input_dim):
    """Check the feature schema before training without reading HDF5 feature arrays."""
    checked = set()
    for record in records:
        slide = record["slide_id"]
        if slide in checked:
            continue
        h5_path = os.path.join(feat_dir, slide + ".h5")
        pt_path = os.path.join(feat_dir, slide + ".pt")
        if os.path.isfile(h5_path):
            with data.h5py.File(h5_path, "r") as handle:
                if "features" not in handle:
                    raise ValueError(f"HDF5 file has no 'features' dataset: {h5_path}")
                shape = tuple(handle["features"].shape)
        else:
            # Inspect tensor metadata without allocating its feature storage on CPU/GPU.
            features = torch.load(pt_path, map_location="meta", weights_only=True)
            if isinstance(features, dict):
                features = features.get("features", features.get("data"))
            shape = tuple(features.shape) if hasattr(features, "shape") else ()
        if len(shape) != 2 or shape[0] == 0 or shape[1] != input_dim:
            raise ValueError(f"Invalid features for {slide}: shape={shape}, expected [N>0, {input_dim}]. "
                             "Check --feat-dir and --input-dim.")
        checked.add(slide)
    print(f"Feature schema verified: {len(checked)} slides, input_dim={input_dim}")


def _load_saved_gene_normalization(meta_path, expr_raw, genes, pathways):
    with np.load(meta_path, allow_pickle=True) as meta:
        saved_pathways = [str(x) for x in meta["pathways"]]
        if saved_pathways != list(pathways):
            raise ValueError(f"Saved pathways in {meta_path} differ from current pathway matrix")
        if [str(x) for x in meta["common_genes"]] != list(genes):
            raise ValueError(f"Saved common_genes in {meta_path} differ from current expression/pathway files")
        mean = pd.Series(np.asarray(meta["gene_mean"], dtype=np.float64), index=genes)
        std = pd.Series(np.asarray(meta["gene_std"], dtype=np.float64), index=genes)
    if not np.isfinite(mean.to_numpy()).all() or not np.isfinite(std.to_numpy()).all() or (std.to_numpy() <= 0).any():
        raise ValueError(f"Invalid saved gene normalization in {meta_path}")
    expr_z = ((expr_raw - mean) / std).fillna(0.0).astype(np.float32)
    return expr_z, mean, std


def _patient_median_risk(predictions):
    frame = pd.DataFrame(predictions)
    patient_risks = frame.groupby("patient_id")["predicted_risk"].mean().to_numpy(dtype=float)
    return float(np.median(patient_risks))


def main():
    args = get_args()
    data.set_seed(args.seed)
    device_id = str(args.device_ids).split(",")[0]
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print(f"Feature directory: {args.feat_dir}; input projection: {args.input_dim} -> {args.hidden_dim}")
    expr_raw, pathway_mask, pathways, genes = data.load_gene_expression_and_mask(args)
    results = []
    test_predictions_by_fold = {}
    fold_train_cutoffs = {}
    fold_val_cutoffs = {}
    time_dependent_auc_rows = []
    cache_dtypes = {
        "none": None,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    cache_dtype = cache_dtypes[args.cache_features]
    feature_cache = load_nvme_memmap_cache(args.nvme_cache_dir) if args.nvme_cache_dir else None
    if feature_cache is None and cache_dtype is not None:
        feature_cache = {}
        print(f"In-RAM feature cache enabled (dtype={args.cache_features}); each slide is read from disk once.")

    args.output_dir = prepare_output_dir(args.output_dir, resume=args.resume)
    run_args = args
    for fold in run_args.fold_list:
        # Settings restored from one checkpoint belong only to that fold.
        args = argparse.Namespace(**vars(run_args))
        data.set_seed(args.seed + int(fold))
        train_rec, val_rec, test_rec = data.read_survival_splits(
            os.path.join(args.csv_dir, f"fold_{fold}.csv"),
            args,
            strict_patient_split=args.strict_patient_split,
        )
        train_rec, val_rec, test_rec = filter_splits_by_pathway(
            (train_rec, val_rec, test_rec), expr_raw, fold=fold,
            missing_pathway=args.missing_pathway, require_test=args.test,
        )
        if not args.nvme_cache_dir:
            validate_feature_dimensions(train_rec + val_rec + test_rec, args.feat_dir, args.input_dim)

        checkpoint = os.path.join(args.output_dir, f"psct_mil_fold_{fold}.pth")
        meta_path = os.path.join(args.output_dir, f"psct_mil_fold_{fold}_pathway_meta.npz")
        config_path = os.path.join(args.output_dir, f"psct_mil_fold_{fold}_config.json")
        reusing_checkpoint = bool(args.resume) and os.path.exists(checkpoint)

        if reusing_checkpoint:
            if not os.path.isfile(meta_path):
                raise FileNotFoundError(
                    f"--resume requested for {checkpoint}, but matching normalization metadata is missing: {meta_path}"
                )
            expr_z, mean, std = _load_saved_gene_normalization(meta_path, expr_raw, genes, pathways)
            print("Loaded saved training gene normalization:", meta_path)
            if os.path.isfile(config_path):
                with open(config_path, "r", encoding="utf-8") as cfg_in:
                    saved_cfg = json.load(cfg_in)
                for key in (
                    "input_dim", "hidden_dim", "pathway_hidden_dim", "num_prototypes",
                    "adapter_rank", "ppa_scale", "use_dustbin", "dustbin_offset_init",
                    "transport_temperature", "transport_iters", "marginal_step",
                    "marginal_relax", "direction_temperature", "direction_init",
                    "dropout", "gene_dropout", "patch_dropout", "morph_init",
                    "unsigned_pathway_mean",
                ):
                    if key in saved_cfg and hasattr(args, key):
                        setattr(args, key, saved_cfg[key])
        else:
            if os.path.lexists(checkpoint):
                raise FileExistsError(f"Refusing to replace an existing checkpoint: {checkpoint}")
            expr_z, mean, std = data.standardize_gene_expression(expr_raw, train_rec)

        test_loader = None
        if args.test:
            test_set = data.PathwaySurvivalMILDataset(
                test_rec, args.feat_dir, expr_z, True,
                feature_cache=feature_cache, cache_dtype=cache_dtype or torch.float16,
            )
            test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0, collate_fn=data.collate_list)
        train_set = data.PathwaySurvivalMILDataset(
            train_rec, args.feat_dir, expr_z, True,
            feature_cache=feature_cache, cache_dtype=cache_dtype or torch.float16,
        )
        val_set = data.PathwaySurvivalMILDataset(
            val_rec, args.feat_dir, expr_z, True,
            feature_cache=feature_cache, cache_dtype=cache_dtype or torch.float16,
        )

        n_ev = args.n_event_per_batch if getattr(args, "n_event_per_batch", 0) > 0 else None
        sampler = data.EventBalancedBatchSampler(train_rec, args.batch_size, n_event_per_batch=n_ev)
        train_loader = DirectBatchLoader(train_set, sampler)
        train_eval_loader = DataLoader(train_set, batch_size=1, shuffle=False, num_workers=0, collate_fn=data.collate_list)
        val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0, collate_fn=data.collate_list)

        model = make_model(args, len(pathways), device, pathway_mask=pathway_mask)
        optimizer, scheduler = build_optimizer_and_scheduler(model, args)

        if not reusing_checkpoint:
            np.savez(
                meta_path,
                pathways=np.asarray(pathways),
                common_genes=np.asarray(genes),
                gene_mean=mean.to_numpy(),
                gene_std=std.to_numpy(),
                pathway_mask=pathway_mask,
            )
            use_fast_val = int(getattr(args, "val_fast_instances", 0)) > 0 and hasattr(model, "forward_batched")
            val_bags_gpu = val_mols_gpu = None
            if use_fast_val:
                val_bags_gpu = torch.stack([
                    sample_fixed_bag(
                        val_set[idx][0], args.val_fast_instances, False
                    )
                    for idx in range(len(val_set))
                ]).to(device)
                val_mols_gpu = torch.stack([
                    torch.as_tensor(expr_z.loc[r["patient_id"]].to_numpy(copy=True), dtype=torch.float32)
                    for r in val_rec
                ]).to(device)

            ema_decay = float(getattr(args, "ema_decay", 0.0))
            use_ema = ema_decay > 0.0
            ema_state = None
            min_ep = int(getattr(args, "min_epoch_select", 1))
            best, bad = -float("inf"), 0

            for epoch in range(args.epochs):
                train_loss, train_cidx = train_epoch(fold, epoch, model, train_loader, optimizer, args, device)
                scheduler.step()
                if use_ema:
                    if ema_state is None:
                        ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    else:
                        for k, v in model.state_dict().items():
                            if v.is_floating_point():
                                ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                            else:
                                ema_state[k].copy_(v)
                eval_state = ema_state if use_ema else None
                if use_fast_val:
                    val_loss, val_cidx = evaluate_fast_val(
                        model, val_rec, val_bags_gpu, val_mols_gpu, state_override=eval_state
                    )
                else:
                    orig = None
                    if eval_state is not None:
                        orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
                        model.load_state_dict(eval_state)
                    val_loss, val_cidx, _ = evaluate(fold, model, val_loader, args, device, "Val")
                    if orig is not None:
                        model.load_state_dict(orig)

                print(f"Epoch {epoch+1}: train-online C-index={train_cidx:.4f}, val patient C-index={val_cidx:.4f}")
                if epoch + 1 >= min_ep:
                    if np.isfinite(val_cidx) and val_cidx > best:
                        best, bad = val_cidx, 0
                        src = eval_state if eval_state is not None else model.state_dict()
                        save_checkpoint(src, checkpoint)
                    else:
                        bad += 1
                    if bad >= args.patience:
                        print(f"Early stopping at epoch {epoch+1}; best val patient C-index={best:.4f}")
                        break
            if val_bags_gpu is not None:
                del val_bags_gpu, val_mols_gpu
            if not np.isfinite(best) or not os.path.isfile(checkpoint):
                raise RuntimeError(f"No valid checkpoint produced for fold {fold}. "
                                   "Check --epochs, --min-epoch-select and validation C-index.")
        else:
            print("Using existing checkpoint:", checkpoint)

        model.load_state_dict(load_state_dict_safe(checkpoint, device))
        _, _, _, train_eval_predictions = evaluate(
            fold, model, train_eval_loader, args, device, "Train(best)", return_predictions=True
        )
        train_cutoff = _patient_median_risk(train_eval_predictions)
        fold_train_cutoffs[int(fold)] = train_cutoff

        val_loss, val_cidx, direction_gate, val_predictions = evaluate(
            fold, model, val_loader, args, device, "Val(best)", return_predictions=True
        )
        val_cutoff = _patient_median_risk(val_predictions)
        fold_val_cutoffs[int(fold)] = val_cutoff

        fold_config = {
            "fold": int(fold),
            "seed": int(args.seed + int(fold)),
            "input_dim": int(args.input_dim),
            "pathway_dim": int(len(pathways)),
            "num_genes": int(len(genes)),
            "hidden_dim": int(args.hidden_dim),
            "pathway_hidden_dim": int(args.pathway_hidden_dim),
            "num_prototypes": int(args.num_prototypes),
            "adapter_rank": int(args.adapter_rank),
            "ppa_scale": float(args.ppa_scale),
            "use_dustbin": bool(args.use_dustbin),
            "dustbin_offset_init": float(args.dustbin_offset_init),
            "transport_temperature": float(args.transport_temperature),
            "transport_iters": int(args.transport_iters),
            "marginal_step": float(args.marginal_step),
            "marginal_relax": float(args.marginal_relax),
            "direction_temperature": float(args.direction_temperature),
            "direction_init": float(args.direction_init),
            "dropout": float(args.dropout),
            "gene_dropout": float(args.gene_dropout),
            "patch_dropout": float(args.patch_dropout),
            "morph_init": float(args.morph_init),
            "unsigned_pathway_mean": bool(args.unsigned_pathway_mean),
            "train_risk_cutoff": train_cutoff,
            "val_risk_cutoff": val_cutoff,
            "n_train_patients": len({r["patient_id"] for r in train_rec}),
            "n_val_patients": len({r["patient_id"] for r in val_rec}),
            "n_test_patients": len({r["patient_id"] for r in test_rec}),
        }
        if not reusing_checkpoint or not os.path.isfile(config_path):
            with open(config_path, "w", encoding="utf-8") as cfg_handle:
                json.dump(fold_config, cfg_handle, indent=2)

        row = {
            "fold": fold,
            "val_loss": val_loss,
            "val_cindex": val_cidx,
            "train_risk_cutoff": train_cutoff,
            "val_risk_cutoff": val_cutoff,
            "direction_gate": direction_gate,
        }
        if test_loader is not None:
            test_loss, test_cidx, direction_gate, test_predictions = evaluate(
                fold, model, test_loader, args, device, "Test", return_predictions=True
            )
            test_average_auc, auc_rows = compute_time_dependent_auc(
                fold, train_rec, test_predictions, args
            )
            row.update(test_loss=test_loss, test_cindex=test_cidx,
                       test_average_auc=test_average_auc,
                       direction_gate=direction_gate)
            test_predictions_by_fold[fold] = test_predictions
            time_dependent_auc_rows.extend(auc_rows)
        results.append(row)
        with open(os.path.join(args.output_dir, "results.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        if test_predictions_by_fold:
            save_test_results_excel(
                args.output_dir, results, test_predictions_by_fold,
                time_dependent_auc=pd.DataFrame(time_dependent_auc_rows),
            )
    if results and "test_cindex" in results[0]:
        values = [x["test_cindex"] for x in results]
        print(f"PSCT-MIL 5-fold Test patient C-index: {np.nanmean(values):.4f} +/- {data.sample_std(values):.4f}")
    auc_values = [
        x.get("test_average_auc", np.nan) for x in results
        if np.isfinite(x.get("test_average_auc", np.nan))
    ]
    if auc_values:
        print(
            f"PSCT-MIL 5-fold Test Average time-dependent AUC: "
            f"{np.mean(auc_values):.4f} +/- {data.sample_std(auc_values):.4f}"
        )
    if test_predictions_by_fold and args.plot_km:
        chosen_cutoffs = (
            fold_train_cutoffs if args.km_risk_cutoff == "train_median"
            else fold_val_cutoffs if args.km_risk_cutoff == "val_median"
            else None
        )
        km_statistics, km_patients, km_at_risk = plot_km_analysis(
            test_predictions_by_fold, args.output_dir, args, fold_cutoffs=chosen_cutoffs
        )
        save_test_results_excel(
            args.output_dir, results, test_predictions_by_fold,
            km_statistics=km_statistics, km_patients=km_patients,
            km_at_risk=km_at_risk,
            time_dependent_auc=pd.DataFrame(time_dependent_auc_rows),
        )


if __name__ == "__main__":
    main()
