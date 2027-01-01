"""Run ALL PSCT-MIL paper experiments (Tables 3, 4, 5, 6 + Figs 2, 3, 6) for any cohort.

Strictly zero-leakage, patient-level 5-fold CV, full-slide test evaluation, resumable.
Does NOT alter the frozen production PSCTMILSurvival model code.
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import survival_data as data
from model import PSCTMILSurvival, cox_ph_loss, psct_mil_loss
from train import (
    DirectBatchLoader,
    build_optimizer_and_scheduler,
    evaluate_fast_val,
    filter_splits_by_pathway,
    load_nvme_memmap_cache,
    load_state_dict_safe,
    make_model,
    prepare_output_dir,
    sample_bag,
    sample_fixed_bag,
)


def _spec(section, desc, model_ov=None, loss_ov=None, train_ov=None, data_ov=None):
    return {
        "section": section,
        "description": desc,
        "model_ov": dict(model_ov or {}),
        "loss_ov": dict(loss_ov or {}),
        "train_ov": dict(train_ov or {}),
        "data_ov": dict(data_ov or {}),
    }


def build_experiment_catalog():
    """Complete catalog matching Tables 3, 4, 5, 6 and Figures 2 & 3 of the paper."""
    cat = {}
    # --- Table 3: Progressive component build-up ---
    cat["T3_0_base_dense_proto"] = _spec(
        "Table3", "Base WSI dense prototype pooling (no PPA/SPPG/SRTA/TIADPG)",
        model_ov={"use_ppa": False, "use_sppg": False, "use_srta": False, "use_tiadpg": False, "base_late_fusion": False},
        loss_ov={"lambda_transport": 0.0, "lambda_mass": 0.0, "lambda_diversity": 0.0, "lambda_dag": 0.0, "lambda_graph_sparse": 0.0},
    )
    cat["T3_0b_base_late_fusion"] = _spec(
        "Table3", "Base paired WSI + pathway late concatenation (no proposed modules)",
        model_ov={"use_ppa": False, "use_sppg": False, "use_srta": False, "use_tiadpg": False, "base_late_fusion": True},
        loss_ov={"lambda_transport": 0.0, "lambda_mass": 0.0, "lambda_diversity": 0.0, "lambda_dag": 0.0, "lambda_graph_sparse": 0.0},
    )
    cat["T3_1_plus_ppa"] = _spec(
        "Table3", "+PPA only",
        model_ov={"use_ppa": True, "use_sppg": False, "use_srta": False, "use_tiadpg": False},
        loss_ov={"lambda_transport": 0.0, "lambda_mass": 0.0, "lambda_dag": 0.0, "lambda_graph_sparse": 0.0},
    )
    cat["T3_2_plus_ppa_sppg"] = _spec(
        "Table3", "+PPA +SPPG",
        model_ov={"use_ppa": True, "use_sppg": True, "use_srta": False, "use_tiadpg": False},
        loss_ov={"lambda_transport": 0.0, "lambda_mass": 0.0, "lambda_dag": 0.0, "lambda_graph_sparse": 0.0},
    )
    cat["T3_3_plus_ppa_sppg_srta"] = _spec(
        "Table3", "+PPA +SPPG +SRTA (w/o TIADPG)",
        model_ov={"use_ppa": True, "use_sppg": True, "use_srta": True, "use_tiadpg": False},
        loss_ov={"lambda_dag": 0.0, "lambda_graph_sparse": 0.0},
    )
    cat["Full_PSCT_MIL"] = _spec("Table3", "Full PSCT-MIL (PPA + SPPG + SRTA + TIADPG)")

    # --- Table 4: Auxiliary objectives ablation ---
    cat["T4_wo_rank"] = _spec("Table4", "w/o L_rank", loss_ov={"lambda_rank": 0.0})
    cat["T4_wo_cost"] = _spec("Table4", "w/o L_cost", loss_ov={"lambda_transport": 0.0})
    cat["T4_wo_mass"] = _spec("Table4", "w/o L_mass", loss_ov={"lambda_mass": 0.0})
    cat["T4_wo_div"] = _spec("Table4", "w/o L_div", loss_ov={"lambda_diversity": 0.0})
    cat["T4_wo_cyc"] = _spec("Table4", "w/o L_cyc (DAG)", loss_ov={"lambda_dag": 0.0})
    cat["T4_wo_sp"] = _spec("Table4", "w/o L_sp (graph sparsity)", loss_ov={"lambda_graph_sparse": 0.0})

    # --- Table 5: Robustness & pathway specificity (controlled molecular perturbations) ---
    cat["T5_shuffled_patients"] = _spec("Table5", "Pathways/genes shuffled across patients", data_ov={"mode": "shuffle_patients"})
    cat["T5_random_kegg_map"] = _spec("Table5", "Random KEGG pathway-gene mapping", data_ov={"mode": "random_mask"})
    cat["T5_mask_10pct"] = _spec("Table5", "10% pathway/gene masking", data_ov={"mode": "mask", "ratio": 0.10})
    cat["T5_mask_30pct"] = _spec("Table5", "30% pathway/gene masking", data_ov={"mode": "mask", "ratio": 0.30})
    cat["T5_mask_50pct"] = _spec("Table5", "50% pathway/gene masking", data_ov={"mode": "mask", "ratio": 0.50})
    cat["T5_gaussian_noise"] = _spec("Table5", "Gaussian perturbation (sigma=0.3)", data_ov={"mode": "gaussian", "sigma": 0.30})
    cat["T5_zero_pathway"] = _spec("Table5", "Zero pathway context", data_ov={"mode": "zero"})

    # --- Table 6: Key design choices ---
    cat["T6_wo_ppa_shared_anchors"] = _spec("Table6", "Shared anchors (w/o PPA)", model_ov={"use_ppa": False})
    cat["T6_wo_sppg_uniform_prior"] = _spec("Table6", "Uniform prior (w/o SPPG)", model_ov={"use_sppg": False})
    cat["T6_wo_srta_dense_softmax"] = _spec("Table6", "Dense softmax transport (w/o SRTA)", model_ov={"use_srta": False})
    cat["T6_wo_dustbin_balanced_srta"] = _spec(
        "Table6", "Strictly balanced SRTA (w/o Dustbin)",
        model_ov={"use_dustbin": False, "transport_temperature": 0.25},
    )
    cat["T6_undirected_graph"] = _spec("Table6", "Transport-induced undirected graph", model_ov={"undirected_graph": True})
    cat["T6_unsigned_kegg_mean"] = _spec("Table6", "Legacy unsigned KEGG mean (Eq. 1)", model_ov={"unsigned_pathway_mean": True})

    # --- Figure 2: Hyperparameter sensitivity (K, S, tau_T, rho) ---
    for k in (8, 12, 24, 32):
        cat[f"F2_K_{k}"] = _spec("Fig2", f"num_prototypes K={k}", model_ov={"num_prototypes": k})
    for s in (1, 2, 4, 8, 10):
        cat[f"F2_S_{s}"] = _spec("Fig2", f"transport_iters S={s}", model_ov={"transport_iters": s})
    for tau in (0.15, 0.25, 0.45, 0.60):
        cat[f"F2_tau_{str(tau).replace('.', 'p')}"] = _spec("Fig2", f"transport_temperature tau_T={tau}", model_ov={"transport_temperature": tau})
    for rho in (0.25, 0.35, 0.65, 0.80):
        cat[f"F2_rho_{str(rho).replace('.', 'p')}"] = _spec("Fig2", f"ppa_scale rho={rho}", model_ov={"ppa_scale": rho})

    # --- Figure 3: Loss weight sensitivity (lambda_r, gamma_T, gamma_G) ---
    for lr_w in (0.1, 0.25, 0.75, 1.0):
        cat[f"F3_lrank_{str(lr_w).replace('.', 'p')}"] = _spec("Fig3", f"lambda_rank={lr_w}", loss_ov={"lambda_rank": lr_w})
    for gt in (0.25, 0.5, 2.0, 4.0):
        cat[f"F3_gammaT_{str(gt).replace('.', 'p')}"] = _spec(
            "Fig3", f"transport loss scale gamma_T={gt}",
            loss_ov={"lambda_transport": 0.05 * gt, "lambda_mass": 0.05 * gt},
        )
    for gg in (0.25, 0.5, 2.0, 4.0):
        cat[f"F3_gammaG_{str(gg).replace('.', 'p')}"] = _spec(
            "Fig3", f"structure loss scale gamma_G={gg}",
            loss_ov={"lambda_diversity": 0.01 * gg, "lambda_dag": 1e-3 * gg, "lambda_graph_sparse": 1e-4 * gg},
        )
    return cat


def apply_molecular_perturbation(expr_z: pd.DataFrame, pathway_mask: np.ndarray, data_ov: dict, seed: int):
    if not data_ov:
        return expr_z, pathway_mask
    mode = data_ov.get("mode", "")
    rng = np.random.default_rng(seed)
    ez = expr_z.copy()
    mask = pathway_mask.copy()
    if mode == "shuffle_patients":
        perm = rng.permutation(len(ez))
        ez = pd.DataFrame(ez.to_numpy()[perm], index=ez.index, columns=ez.columns, dtype=np.float32)
    elif mode == "random_mask":
        # Preserve exact degree per pathway while randomizing gene assignments
        new_mask = np.zeros_like(mask)
        q = mask.shape[1]
        for row_i in range(mask.shape[0]):
            deg = int(mask[row_i].sum())
            if deg > 0:
                cols = rng.choice(q, size=min(deg, q), replace=False)
                new_mask[row_i, cols] = 1.0
        mask = new_mask
    elif mode == "mask":
        ratio = float(data_ov["ratio"])
        drop_mask = rng.random(ez.shape) < ratio
        arr = ez.to_numpy(copy=True)
        arr[drop_mask] = 0.0
        ez = pd.DataFrame(arr, index=ez.index, columns=ez.columns, dtype=np.float32)
    elif mode == "gaussian":
        sigma = float(data_ov["sigma"])
        arr = ez.to_numpy(copy=True) + rng.normal(0.0, sigma, size=ez.shape).astype(np.float32)
        ez = pd.DataFrame(arr, index=ez.index, columns=ez.columns, dtype=np.float32)
    elif mode == "zero":
        ez = pd.DataFrame(np.zeros_like(ez.to_numpy()), index=ez.index, columns=ez.columns, dtype=np.float32)
    return ez, mask


def run_efficiency_benchmark(args, pathway_mask, device, output_dir):
    """Figure 6: Inference latency and peak CUDA memory for bag sizes 1k..50k."""
    print("\n=== Figure 6: Computational Efficiency & Scalability Benchmark ===", flush=True)
    model = make_model(args, pathway_mask.shape[0], device, pathway_mask=pathway_mask)
    model.eval()
    g = torch.randn(pathway_mask.shape[1], device=device)
    rows = []
    for n_inst in (1000, 5000, 10000, 20000, 35000, 50000):
        x = torch.randn(n_inst, args.input_dim, device=device)
        # Warmup
        with torch.no_grad():
            _ = model(x, g, return_aux=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        reps = 10
        with torch.no_grad():
            for _ in range(reps):
                _ = model(x, g, return_aux=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        else:
            peak_mb = 0.0
        ms = (time.perf_counter() - t0) * 1000.0 / reps
        rows.append({"bag_size": n_inst, "inference_ms": round(ms, 3), "peak_vram_mb": round(peak_mb, 2)})
        print(f"  N={n_inst:6d}: {ms:7.2f} ms | peak VRAM={peak_mb:7.1f} MB", flush=True)
        del x
        if device.type == "cuda":
            torch.cuda.empty_cache()
    eff_path = os.path.join(output_dir, "fig6_efficiency.json")
    with open(eff_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    return rows


def save_summary(output_dir, results, catalog):
    json_path = os.path.join(output_dir, "paper_experiments_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    df = pd.DataFrame(results)
    summary_rows = []
    for name, spec in catalog.items():
        sub = df[df["experiment"] == name] if not df.empty else pd.DataFrame()
        if sub.empty:
            continue
        vals = sub["val_cindex"].astype(float).to_numpy()
        tests = sub["test_cindex"].astype(float).to_numpy()
        summary_rows.append({
            "section": spec["section"],
            "experiment": name,
            "description": spec["description"],
            "n_folds": len(sub),
            "val_mean": float(np.mean(vals)),
            "val_std": data.sample_std(vals),
            "test_mean": float(np.mean(tests)),
            "test_std": data.sample_std(tests),
            "folds": [round(float(x), 4) for x in tests],
        })
    sum_df = pd.DataFrame(summary_rows)
    xlsx_path = os.path.join(output_dir, "paper_experiments_summary.xlsx")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        sum_df.to_excel(writer, sheet_name="Summary", index=False)
        if not df.empty:
            df.to_excel(writer, sheet_name="PerFold", index=False)


def main():
    p = argparse.ArgumentParser(description="Run all PSCT-MIL paper experiments for a cohort")
    p.add_argument("--cohort", required=True)
    p.add_argument("--feat-dir", required=True)
    p.add_argument("--csv-dir", required=True)
    p.add_argument("--survival-csv", required=True)
    p.add_argument("--gene-expression", required=True)
    p.add_argument("--pathway-map", required=True)
    p.add_argument("--output-dir", required=True,
                   help="Fresh runs use a numbered subdirectory if this directory exists")
    p.add_argument("--sections", nargs="+", default=["Table3", "Table4", "Table5", "Table6", "Fig2", "Fig3", "Fig6"])
    p.add_argument("--nvme-cache-dir", default="")
    p.add_argument("--cache-features", choices=("none", "fp16", "bf16", "fp32"), default="fp16")
    p.add_argument("--device-ids", default="0")
    p.add_argument("--seed", type=int, default=42)
    # All model/training defaults match frozen PSCT-MIL v2 (can be overridden per cohort without code changes!)
    p.add_argument("--input-dim", type=int, default=1536)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--pathway-hidden-dim", type=int, default=128)
    p.add_argument("--num-prototypes", type=int, default=16)
    p.add_argument("--adapter-rank", type=int, default=32)
    p.add_argument("--ppa-scale", type=float, default=0.50)
    p.add_argument("--dustbin-offset-init", type=float, default=-1.5)
    p.add_argument("--transport-temperature", type=float, default=0.35)
    p.add_argument("--transport-iters", type=int, default=6)
    p.add_argument("--marginal-step", type=float, default=0.50)
    p.add_argument("--marginal-relax", type=float, default=0.20)
    p.add_argument("--direction-temperature", type=float, default=0.15)
    p.add_argument("--direction-init", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.40)
    p.add_argument("--gene-dropout", type=float, default=0.30)
    p.add_argument("--patch-dropout", type=float, default=0.40)
    p.add_argument("--morph-init", type=float, default=-0.5)
    p.add_argument("--unsigned-pathway-mean", action="store_true")
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--patience", type=int, default=14)
    p.add_argument("--min-epoch-select", type=int, default=5)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--pathway-lr", type=float, default=8e-4)
    p.add_argument("--wsi-lr", type=float, default=2e-4)
    p.add_argument("--gate-lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=2e-2)
    p.add_argument("--pathway-wd", type=float, default=0.50)
    p.add_argument("--wsi-wd", type=float, default=0.15)
    p.add_argument("--ema-decay", type=float, default=0.80)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-event-per-batch", type=int, default=8)
    p.add_argument("--max-instances", type=int, default=1024)
    p.add_argument("--val-fast-instances", type=int, default=2048)
    p.add_argument("--eval-max-instances", type=int, default=0)
    p.add_argument("--lambda-rank", type=float, default=0.5)
    p.add_argument("--lambda-transport", type=float, default=0.05)
    p.add_argument("--lambda-mass", type=float, default=0.05)
    p.add_argument("--lambda-entropy", type=float, default=0.0)
    p.add_argument("--lambda-diversity", type=float, default=0.01)
    p.add_argument("--lambda-dag", type=float, default=1e-3)
    p.add_argument("--lambda-graph-sparse", type=float, default=1e-4)
    p.add_argument("--use-dustbin", dest="use_dustbin", action="store_true")
    p.add_argument("--no-dustbin", dest="use_dustbin", action="store_false")
    p.add_argument("--resume", action="store_true",
                   help="Resume from existing paper_experiments_results.json in --output-dir")
    p.add_argument("--overwrite", action="store_true",
                   help="Deprecated alias for a fresh run. Previous runs are preserved.")
    p.set_defaults(use_dustbin=True, unsigned_pathway_mean=False, missing_pathway="drop")
    args = p.parse_args()
    if args.overwrite and args.resume:
        raise ValueError("Cannot specify both --overwrite and --resume")

    device = torch.device(f"cuda:{str(args.device_ids).split(',')[0]}" if torch.cuda.is_available() else "cpu")
    print(f"=== PSCT-MIL Paper Experiments | Cohort={args.cohort} | Device={device} ===", flush=True)

    expr_raw, pathway_mask, pathways, genes = data.load_gene_expression_and_mask(args)
    cache_dtypes = {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    cache_dtype = cache_dtypes[args.cache_features]
    feature_cache = load_nvme_memmap_cache(args.nvme_cache_dir) if args.nvme_cache_dir else (
        {} if cache_dtype is not None else None
    )

    args.output_dir = prepare_output_dir(args.output_dir, resume=args.resume)
    if "Fig6" in args.sections:
        run_efficiency_benchmark(args, pathway_mask, device, args.output_dir)

    splits_by_fold = {}
    for fold in range(1, 6):
        tr, va, te = data.read_survival_splits(
            os.path.join(args.csv_dir, f"fold_{fold}.csv"), args, strict_patient_split=True
        )
        tr, va, te = filter_splits_by_pathway((tr, va, te), expr_raw, fold=fold, missing_pathway="drop", require_test=True)
        ez, _, _ = data.standardize_gene_expression(expr_raw, tr)
        splits_by_fold[fold] = (tr, va, te, ez)

    # Pre-warm RAM cache once if not using NVMe memmap
    if feature_cache is not None and not args.nvme_cache_dir:
        all_sids = sorted({r["slide_id"] for f in range(1, 6) for sp in splits_by_fold[f][:3] for r in sp})
        t0 = time.time()
        for sid in all_sids:
            if sid not in feature_cache:
                feature_cache[sid] = data.load_bag_features(args.feat_dir, sid, expected_dim=args.input_dim, dtype=cache_dtype)
        print(f"Pre-cached {len(feature_cache)} slides into RAM in {time.time() - t0:.1f}s", flush=True)

    catalog = build_experiment_catalog()
    selected = [k for k, v in catalog.items() if v["section"] in set(args.sections)]

    json_path = os.path.join(args.output_dir, "paper_experiments_results.json")
    results = json.loads(Path(json_path).read_text(encoding="utf-8")) if (args.resume and os.path.isfile(json_path)) else []
    done_keys = {(r["experiment"], int(r["fold"])) for r in results}

    for exp_name in selected:
        spec = catalog[exp_name]
        run_args = copy.deepcopy(args)
        for k, v in spec["train_ov"].items():
            setattr(run_args, k, v)
        for k, v in spec["loss_ov"].items():
            setattr(run_args, k, v)
        lw = {
            k: getattr(run_args, k)
            for k in ("lambda_rank", "lambda_transport", "lambda_mass", "lambda_entropy",
                      "lambda_diversity", "lambda_dag", "lambda_graph_sparse")
        }
        t_exp = time.time()
        f_vals, f_tests = [], []
        for fold in range(1, 6):
            if (exp_name, fold) in done_keys:
                rec = [r for r in results if r["experiment"] == exp_name and int(r["fold"]) == fold][-1]
                f_vals.append(rec["val_cindex"]); f_tests.append(rec["test_cindex"])
                continue
            data.set_seed(args.seed + fold)
            tr, va, te, ez_base = splits_by_fold[fold]
            ez, mask_fold = apply_molecular_perturbation(ez_base, pathway_mask, spec["data_ov"], seed=args.seed * 100 + fold)

            train_set = data.PathwaySurvivalMILDataset(tr, run_args.feat_dir, ez, True, feature_cache=feature_cache, cache_dtype=cache_dtype or torch.float16)
            val_set = data.PathwaySurvivalMILDataset(va, run_args.feat_dir, ez, True, feature_cache=feature_cache, cache_dtype=cache_dtype or torch.float16)
            test_set = data.PathwaySurvivalMILDataset(te, run_args.feat_dir, ez, True, feature_cache=feature_cache, cache_dtype=cache_dtype or torch.float16)

            n_ev = min(run_args.n_event_per_batch, sum(1 for r in tr if r["event"] > 0)) if run_args.n_event_per_batch > 0 else None
            sampler = data.EventBalancedBatchSampler(tr, run_args.batch_size, n_event_per_batch=n_ev)
            train_loader = DirectBatchLoader(train_set, sampler)
            val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0, collate_fn=data.collate_list)

            model = make_model(run_args, mask_fold.shape[0], device, pathway_mask=mask_fold, **spec["model_ov"])
            optimizer, scheduler = build_optimizer_and_scheduler(model, run_args)

            use_fast_val = int(run_args.val_fast_instances) > 0
            if use_fast_val:
                val_bags_gpu = torch.stack([sample_fixed_bag(val_set[i][0], run_args.val_fast_instances, False) for i in range(len(val_set))]).to(device)
                val_mols_gpu = torch.stack([torch.as_tensor(ez.loc[r["patient_id"]].to_numpy(copy=True), dtype=torch.float32) for r in va]).to(device)
            else:
                val_bags_gpu = None
                val_mols_gpu = None

            @torch.no_grad()
            def _eval_full_val(state_override=None):
                saved = None
                if state_override is not None:
                    saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    model.load_state_dict(state_override, strict=True)
                model.eval()
                pids, times, events, risks = [], [], [], []
                slide_to_patient = {str(r["slide_id"]): str(r["patient_id"]) for r in val_set.records}
                for batch in val_loader:
                    for x, mol, _, t_val, e_val, sid in batch:
                        x_in = sample_bag(x, run_args.eval_max_instances, False).to(device, non_blocking=True)
                        rk = model(x_in, mol.to(device, non_blocking=True), return_aux=False)
                        pids.append(slide_to_patient.get(str(sid), data._patient_id(str(sid))))
                        times.append(float(t_val.item()))
                        events.append(float(e_val.item()))
                        risks.append(float(rk.item()))
                if saved is not None:
                    model.load_state_dict(saved, strict=True)
                _, pt, pe, pr = data.aggregate_patient_predictions(pids, times, events, risks)
                return data._concordance(pt, pr, pe)

            ema_decay = float(run_args.ema_decay)
            use_ema = ema_decay > 0.0
            ema_state = None
            best_score, best_state, bad = -float("inf"), None, 0

            for epoch in range(run_args.epochs):
                model.train()
                for batch in train_loader:
                    optimizer.zero_grad(set_to_none=True)
                    xs = [sample_fixed_bag(x, run_args.max_instances, True) for x, *_ in batch]
                    mols = [mol for _, mol, *_ in batch]
                    ts = [t.view(1) for _, _, _, t, _, _ in batch]
                    es = [e.view(1) for _, _, _, _, e, _ in batch]
                    x_b = torch.stack(xs, dim=0).to(device, non_blocking=True)
                    mol_b = torch.stack(mols, dim=0).to(device, non_blocking=True)
                    time_b = torch.cat(ts).to(device, non_blocking=True)
                    event_b = torch.cat(es).to(device, non_blocking=True)
                    risk, aux = model.forward_batched(x_b, mol_b, return_aux=True)
                    loss, _ = psct_mil_loss(risk, time_b, event_b, aux, **lw)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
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
                    _, vci = evaluate_fast_val(model, va, val_bags_gpu, val_mols_gpu, state_override=eval_state)
                else:
                    vci = _eval_full_val(state_override=eval_state)
                if epoch + 1 >= run_args.min_epoch_select:
                    if np.isfinite(vci) and vci > best_score:
                        best_score, bad = vci, 0
                        src = eval_state if eval_state is not None else model.state_dict()
                        best_state = {k: v.detach().cpu().clone() for k, v in src.items()}
                    else:
                        bad += 1
                    if bad >= run_args.patience:
                        break

            if val_bags_gpu is not None:
                del val_bags_gpu, val_mols_gpu
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()

            @torch.no_grad()
            def eval_split(dset):
                pids, times, events, risks = [], [], [], []
                for idx in range(len(dset)):
                    x, mol, _, t_val, e_val, _ = dset[idx]
                    r_rec = dset.records[idx]
                    x_in = sample_bag(x, run_args.eval_max_instances, False).to(device, non_blocking=True)
                    rk = model(x_in, mol.to(device, non_blocking=True), return_aux=False)
                    pids.append(r_rec["patient_id"]); times.append(r_rec["time"])
                    events.append(r_rec["event"]); risks.append(float(rk.item()))
                _, pt, pe, pr = data.aggregate_patient_predictions(pids, times, events, risks)
                return data._concordance(pt, pr, pe)

            val_ci = eval_split(val_set)
            test_ci = eval_split(test_set)
            f_vals.append(val_ci); f_tests.append(test_ci)
            results.append({
                "cohort": args.cohort,
                "section": spec["section"],
                "experiment": exp_name,
                "fold": fold,
                "val_cindex": float(val_ci),
                "test_cindex": float(test_ci),
            })
            done_keys.add((exp_name, fold))
            save_summary(args.output_dir, results, catalog)
        print(
            f"[{spec['section']} | {exp_name}] Val={np.mean(f_vals):.4f}+/-{data.sample_std(f_vals):.4f} | "
            f"Test={np.mean(f_tests):.4f}+/-{data.sample_std(f_tests):.4f} | "
            f"folds={[round(x, 4) for x in f_tests]} ({time.time() - t_exp:.1f}s)",
            flush=True,
        )
    print("\nALL PAPER EXPERIMENTS COMPLETE FOR", args.cohort, flush=True)


if __name__ == "__main__":
    main()
