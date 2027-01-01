"""Shared survival data utilities, independent of legacy CPDMIL models.

Includes strict patient-level leakage checks, TCGA tumor-sample filtering,
patient-deduplicated pathway standardization, patient-level metric aggregation,
and vectorized tie-aware Harrell's C-index.
"""
import os
import random
import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_table(path):
    return pd.read_csv(path, sep=None, engine="python")


def _patient_id(value):
    text = str(value).strip()
    stem = text.split(".")[0]
    parts = stem.split("-")
    if len(parts) >= 3 and parts[0].upper() == "TCGA":
        return "-".join(parts[:3]).upper()
    return "-".join(parts[:3]).upper()


def tcga_sample_type_code(value):
    """Extract the 2-digit TCGA sample-type code (e.g. '01' tumor, '11' normal)."""
    text = str(value).strip().split(".")[0].upper()
    parts = text.split("-")
    if len(parts) >= 4 and parts[0] == "TCGA" and len(parts[3]) >= 2 and parts[3][:2].isdigit():
        return parts[3][:2]
    return ""


def filter_tcga_tumor_columns(columns):
    """Drop TCGA normal-tissue samples (codes 10-19) when sample-type codes exist.

    Non-TCGA barcodes or 12-character patient-level TCGA IDs (without a sample-type
    segment) are kept unchanged.
    """
    codes = [tcga_sample_type_code(col) for col in columns]
    if not any(codes):
        return np.ones(len(columns), dtype=bool), 0
    keep = np.asarray([not (code.isdigit() and 10 <= int(code) <= 19) for code in codes], dtype=bool)
    dropped = int((~keep).sum())
    if not keep.any():
        return np.ones(len(columns), dtype=bool), 0
    return keep, dropped


def load_bag_features(feat_dir, slide_id, expected_dim=None, dtype=torch.float32):
    """Load slide features supporting both HDF5 (.h5) and PyTorch (.pt) formats."""
    h5_path = os.path.join(feat_dir, slide_id + ".h5")
    pt_path = os.path.join(feat_dir, slide_id + ".pt")
    if os.path.isfile(h5_path):
        with h5py.File(h5_path, "r") as handle:
            if "features" not in handle:
                raise ValueError(f"HDF5 file has no 'features' dataset: {h5_path}")
            x = torch.from_numpy(handle["features"][:]).to(dtype=dtype)
    elif os.path.isfile(pt_path):
        try:
            x = torch.load(pt_path, map_location="cpu", weights_only=True)
        except TypeError:
            x = torch.load(pt_path, map_location="cpu")
        if isinstance(x, dict):
            x = x.get("features", x.get("data"))
        x = torch.as_tensor(x).to(dtype=dtype)
    else:
        raise FileNotFoundError(f"Feature file not found: {h5_path} or {pt_path}")
    if x.ndim == 3 and x.shape[0] == 1:
        x = x.squeeze(0)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"Expected nonempty [N, D] features for {slide_id}, got {tuple(x.shape)}")
    if expected_dim is not None and x.shape[1] != int(expected_dim):
        raise ValueError(
            f"Feature shape {tuple(x.shape)} for {slide_id} does not match expected dim {expected_dim}"
        )
    return x


def load_pathway_scores(args):
    print("Loading gene expression and pathway mapping...")
    expr = _read_table(args.gene_expression)
    expr = expr.set_index(expr.columns[0])
    expr.index = expr.index.astype(str).str.strip().str.upper()
    expr = expr.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    if expr.index.has_duplicates:
        expr = expr.groupby(level=0).mean()

    keep_mask, dropped_normals = filter_tcga_tumor_columns(expr.columns)
    if dropped_normals > 0:
        expr = expr.loc[:, keep_mask]
        print(f"TCGA sample-type guard: excluded {dropped_normals} normal-tissue expression sample(s) (codes 10-19)")

    mapping = pd.read_csv(args.pathway_map, index_col=0)
    mapping.index = mapping.index.astype(str)
    mapping.columns = mapping.columns.astype(str).str.strip().str.upper()
    if mapping.columns.has_duplicates:
        mapping = mapping.T.groupby(level=0).mean().T

    common = expr.index.intersection(mapping.columns)
    if len(common) == 0:
        raise ValueError("No common gene symbols between expression and pathway mapping")
    weights = mapping.loc[:, common].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    denom = weights.sum(axis=1).replace(0, np.nan)
    scores = weights.dot(expr.loc[common]).div(denom, axis=0).T.fillna(0.0)
    scores.index = [_patient_id(x) for x in scores.index]
    scores = scores.groupby(level=0).mean()
    print(f"Pathway scores: {scores.shape[0]} patients x {scores.shape[1]} pathways ({len(common)} genes)")
    return scores.astype(np.float32), list(common)


def load_gene_expression_and_mask(args):
    """Load patient-level tumor gene expression aligned with a binary KEGG pathway mask.

    Applies the TCGA normal-tissue sample-type guard (codes 10-19) and averages
    multiple tumor aliquots per patient, returning gene expression [N_patients, Q]
    and binary pathway membership mask [P, Q] for signed KEGG-masked aggregation.
    """
    print("Loading gene expression and binary KEGG pathway mask...")
    expr = _read_table(args.gene_expression)
    expr = expr.set_index(expr.columns[0])
    expr.index = expr.index.astype(str).str.strip().str.upper()
    expr = expr.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    if expr.index.has_duplicates:
        expr = expr.groupby(level=0).mean()

    keep_mask, dropped_normals = filter_tcga_tumor_columns(expr.columns)
    if dropped_normals > 0:
        expr = expr.loc[:, keep_mask]
        print(f"TCGA sample-type guard: excluded {dropped_normals} normal-tissue expression sample(s) (codes 10-19)")

    mapping = pd.read_csv(args.pathway_map, index_col=0)
    mapping.index = mapping.index.astype(str)
    mapping.columns = mapping.columns.astype(str).str.strip().str.upper()
    if mapping.columns.has_duplicates:
        mapping = mapping.T.groupby(level=0).mean().T

    common = list(expr.index.intersection(mapping.columns))
    if len(common) == 0:
        raise ValueError("No common gene symbols between expression and pathway mapping")

    expr_patients = expr.loc[common].T
    expr_patients.index = [_patient_id(x) for x in expr_patients.index]
    expr_patients = expr_patients.groupby(level=0).mean().astype(np.float32)

    weights = mapping.loc[:, common].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    pathway_mask = (weights.to_numpy(dtype=np.float32) != 0.0).astype(np.float32)
    pathways = list(mapping.index)
    print(
        f"Gene-pathway data: {expr_patients.shape[0]} patients x {len(common)} genes "
        f"-> {len(pathways)} KEGG pathways ({int(pathway_mask.sum())} pathway-gene links)"
    )
    return expr_patients, pathway_mask, pathways, common


def standardize_gene_expression(expr_patients, train_records):
    """Fit gene-level z-score normalization strictly on unique training-fold patients."""
    ids = list(dict.fromkeys(r["patient_id"] for r in train_records if r["patient_id"] in expr_patients.index))
    if not ids:
        raise ValueError("No training patients have gene expression for standardization")
    train = expr_patients.loc[ids]
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std = std.where(np.isfinite(std) & (std > 1e-12), 1.0).fillna(1.0)
    return ((expr_patients - mean) / std).fillna(0.0).astype(np.float32), mean, std


def _validate_patient_label_consistency(records, split_name):
    by_patient = {}
    for record in records:
        pid = record["patient_id"]
        label = (float(record["time"]), float(record["event"]))
        if pid in by_patient:
            prev_time, prev_event = by_patient[pid]
            if not (np.isclose(prev_time, label[0], rtol=0.0, atol=1e-6) and prev_event == label[1]):
                raise ValueError(
                    f"Inconsistent survival labels for patient {pid} in {split_name}: "
                    f"(time={prev_time}, event={prev_event}) vs (time={label[0]}, event={label[1]})"
                )
        else:
            by_patient[pid] = label


def read_survival_splits(path, args, strict_patient_split=False):
    fold = pd.read_csv(path)
    missing_columns = [column for column in ("train", "val") if column not in fold.columns]
    if missing_columns:
        raise ValueError(f"Missing split columns {missing_columns} in {path}; found {list(fold.columns)}")
    surv = pd.read_csv(args.survival_csv)
    slide_col = "slide_id" if "slide_id" in surv else "file_name"
    surv[slide_col] = surv[slide_col].astype(str).str.replace(r"\.(pt|h5)$", "", regex=True)

    lookup = {}
    for _, row in surv.iterrows():
        sid = str(row[slide_col])
        if sid not in lookup:
            lookup[sid] = row

    case_lookup = {}
    if "case_id" in surv.columns:
        for _, row in surv.iterrows():
            cid = str(row["case_id"]).strip()
            if cid and cid.lower() != "nan":
                case_lookup.setdefault(cid, []).append(row)

    diagnostics = {}

    def records(column):
        out = []
        seen_slides = set()
        counts = {
            "input": 0, "unmatched_survival": 0, "missing_features": 0,
            "invalid_time": 0, "invalid_censorship": 0, "duplicate_slides": 0, "kept": 0,
        }
        diagnostics[column] = counts
        if column not in fold:
            return out
        counts["input"] = int(fold[column].notna().sum())
        for item in fold[column].dropna().astype(str):
            clean_item = item.strip()
            clean_item = clean_item[:-3] if (clean_item.endswith(".pt") or clean_item.endswith(".h5")) else clean_item
            if clean_item in lookup:
                matched_rows = [lookup[clean_item]]
            elif clean_item in case_lookup:
                matched_rows = case_lookup[clean_item]
            else:
                counts["unmatched_survival"] += 1
                continue

            for row in matched_rows:
                actual_slide = str(row.get("slide_id", row.get("file_name", clean_item))).strip()
                actual_slide = actual_slide[:-3] if (actual_slide.endswith(".pt") or actual_slide.endswith(".h5")) else actual_slide
                if actual_slide in seen_slides:
                    counts["duplicate_slides"] += 1
                    continue

                pt = os.path.join(args.feat_dir, actual_slide + ".pt")
                h5 = os.path.join(args.feat_dir, actual_slide + ".h5")
                if not os.path.isfile(pt) and not os.path.isfile(h5):
                    counts["missing_features"] += 1
                    continue

                time_val = pd.to_numeric(row.get("survival_days", row.get("survival_months", np.nan)), errors="coerce")
                if not np.isfinite(time_val) or time_val <= 0:
                    counts["invalid_time"] += 1
                    continue
                if "censorship" in row and pd.notna(row.get("censorship", np.nan)):
                    censorship = pd.to_numeric(row.get("censorship", np.nan), errors="coerce")
                    if not np.isfinite(censorship) or censorship not in (0.0, 1.0):
                        counts["invalid_censorship"] += 1
                        continue
                    event_val = float(1.0 - censorship)
                elif "event" in row and pd.notna(row.get("event", np.nan)):
                    ev = pd.to_numeric(row.get("event", np.nan), errors="coerce")
                    if not np.isfinite(ev) or ev not in (0.0, 1.0):
                        counts["invalid_censorship"] += 1
                        continue
                    event_val = float(ev)
                else:
                    counts["invalid_censorship"] += 1
                    continue

                raw_case = row.get("case_id", None) if "case_id" in row else None
                if raw_case is not None and pd.notna(raw_case) and str(raw_case).strip():
                    pid = _patient_id(raw_case)
                else:
                    pid = _patient_id(actual_slide)

                seen_slides.add(actual_slide)
                out.append({
                    "slide_id": actual_slide,
                    "patient_id": pid,
                    "time": float(time_val),
                    "event": event_val,
                })
        counts["kept"] = len(out)
        return out

    train, val, test = (records(x) for x in ("train", "val", "test"))
    train_patients = {r["patient_id"] for r in train}
    val_raw_patients = {r["patient_id"] for r in val}
    test_raw_patients = {r["patient_id"] for r in test}

    overlap_train_val = sorted(train_patients & val_raw_patients)
    overlap_train_test = sorted(train_patients & test_raw_patients)
    overlap_val_test = sorted(val_raw_patients & test_raw_patients)
    if strict_patient_split and (overlap_train_val or overlap_train_test or overlap_val_test):
        raise ValueError(
            f"Patient leakage detected in raw split {path}: "
            f"train&val={overlap_train_val[:10]} ({len(overlap_train_val)}), "
            f"train&test={overlap_train_test[:10]} ({len(overlap_train_test)}), "
            f"val&test={overlap_val_test[:10]} ({len(overlap_val_test)})"
        )

    val_before = len(val)
    val = [r for r in val if r["patient_id"] not in train_patients]
    val_patients = {r["patient_id"] for r in val}
    test_before = len(test)
    test = [r for r in test if r["patient_id"] not in train_patients and r["patient_id"] not in val_patients]
    removed = (val_before - len(val)) + (test_before - len(test))
    if removed:
        print(
            f"Patient leakage guard: removed {removed} overlapping slide(s) from val/test "
            f"(train&val={len(overlap_train_val)}, train&test={len(overlap_train_test)}, "
            f"val&test={len(overlap_val_test)})"
        )

    for split_name, split_records in (("train", train), ("val", val), ("test", test)):
        _validate_patient_label_consistency(split_records, f"{os.path.basename(path)}:{split_name}")

    result = (train, val, test)
    print(
        os.path.basename(path),
        "slides train/val/test:", *(len(x) for x in result),
        "| patients:", *(len({r["patient_id"] for r in x}) for x in result),
    )
    for column, counts in diagnostics.items():
        print(f"  {column}: " + ", ".join(f"{key}={value}" for key, value in counts.items()))
    if not result[0] or not result[1]:
        raise ValueError(
            f"Empty train/val split in {path}\n"
            f"Feature directory (--feat-dir): {args.feat_dir}\n"
            f"Survival CSV (--survival-csv): {args.survival_csv}\n"
            f"Filtering counts before patient leakage guard: {diagnostics}\n"
            f"Patient leakage guard removed val={val_before - len(val)}, test={test_before - len(test)}.\n"
            "Check that --feat-dir contains matching .pt/.h5 feature files, split IDs match "
            "the survival CSV, and survival time/censorship labels are valid."
        )
    return result


def standardize_pathways(scores, train_records):
    """Fit z-score normalization strictly on unique training-fold patients."""
    ids = list(dict.fromkeys(r["patient_id"] for r in train_records if r["patient_id"] in scores.index))
    if not ids:
        raise ValueError("No training patients have pathway scores for standardization")
    train = scores.loc[ids]
    mean = train.mean()
    std = train.std()
    std = std.where(np.isfinite(std) & (std > 1e-12), 1.0).fillna(1.0)
    return ((scores - mean) / std).fillna(0.0).astype(np.float32), mean, std


class PathwaySurvivalMILDataset(Dataset):
    def __init__(
        self, records, feat_dir, pathway_scores, require_pathway=True,
        feature_cache=None, cache_dtype=torch.float32,
    ):
        self.records, self.feat_dir, self.scores = records, feat_dir, pathway_scores
        self.require_pathway = require_pathway
        self.feature_cache = feature_cache
        self.cache_dtype = cache_dtype

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        slide_id = r["slide_id"]
        if self.feature_cache is not None:
            x = self.feature_cache.get(slide_id)
            if x is None:
                x = load_bag_features(self.feat_dir, slide_id, dtype=self.cache_dtype)
                self.feature_cache[slide_id] = x
        else:
            x = load_bag_features(self.feat_dir, slide_id, dtype=torch.float32)
        pid = r["patient_id"]
        present = pid in self.scores.index
        if self.require_pathway and not present:
            raise KeyError(f"No gene expression for {pid}")
        values = self.scores.loc[pid].to_numpy(copy=True) if present else np.zeros(self.scores.shape[1], dtype=np.float32)
        pathway = torch.as_tensor(values).float()
        return (
            x,
            pathway,
            torch.tensor(float(present)),
            torch.tensor(r["time"], dtype=torch.float32),
            torch.tensor(r["event"], dtype=torch.float32),
            slide_id,
        )


class EventBalancedBatchSampler:
    """Build batches with both observed events and censored samples without in-batch duplicates."""

    def __init__(self, records, batch_size, n_event_per_batch=None):
        self.records = list(records)
        self.events = np.array([i for i, r in enumerate(records) if r["event"] > 0], dtype=int)
        self.censored = np.array([i for i, r in enumerate(records) if r["event"] <= 0], dtype=int)
        self.batch_size = max(2, int(batch_size))
        if len(self.events) == 0 or len(self.censored) == 0:
            raise ValueError("Balanced survival batches require both events and censored samples")
        if n_event_per_batch is not None and int(n_event_per_batch) > 0:
            desired_event = min(int(n_event_per_batch), self.batch_size - 1)
        else:
            desired_event = max(1, self.batch_size // 4)
        self.n_event = min(desired_event, len(self.events))
        self.n_censored = min(self.batch_size - self.n_event, len(self.censored))
        if self.n_event < 1 or self.n_censored < 1:
            raise ValueError("Balanced survival batches require at least one event and one censored sample")
        self.steps = max(
            int(np.ceil(len(self.events) / self.n_event)),
            int(np.ceil(len(self.censored) / self.n_censored)),
        )

    def __len__(self):
        return self.steps

    @staticmethod
    def _draw_chunks(pool, chunk_size, steps):
        """Yield `steps` chunks of `chunk_size` distinct indices from `pool`."""
        n = len(pool)
        chunks = []
        buf = np.random.permutation(pool).tolist()
        cursor = 0
        for _ in range(steps):
            chosen = []
            chosen_set = set()
            while len(chosen) < chunk_size:
                if cursor >= len(buf):
                    buf = np.random.permutation(pool).tolist()
                    cursor = 0
                candidate = buf[cursor]
                cursor += 1
                if candidate not in chosen_set:
                    chosen.append(candidate)
                    chosen_set.add(candidate)
                    if len(chosen_set) == n:
                        break
            chunks.append(chosen)
        return chunks

    def __iter__(self):
        event_chunks = self._draw_chunks(self.events, self.n_event, self.steps)
        censored_chunks = self._draw_chunks(self.censored, self.n_censored, self.steps)
        for ev_chunk, cens_chunk in zip(event_chunks, censored_chunks):
            batch = ev_chunk + cens_chunk
            np.random.shuffle(batch)
            yield batch


def collate_list(batch):
    return batch


def aggregate_patient_predictions(patient_ids, times, events, risks):
    """Aggregate slide-level predictions to patient level (mean risk per patient).

    Verifies that all slides belonging to the same patient share identical survival
    time and event indicator, preventing multi-slide pseudo-replication in metrics.
    """
    if not (len(patient_ids) == len(times) == len(events) == len(risks)):
        raise ValueError("Mismatched lengths in aggregate_patient_predictions")
    if len(patient_ids) == 0:
        return [], np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    grouped = {}
    for pid, t, e, r in zip(patient_ids, times, events, risks):
        pid_str = str(pid)
        t_val, e_val, r_val = float(t), float(e), float(r)
        if pid_str not in grouped:
            grouped[pid_str] = [t_val, e_val, [r_val]]
        else:
            prev_t, prev_e, r_list = grouped[pid_str]
            if not (np.isclose(prev_t, t_val, rtol=0.0, atol=1e-6) and prev_e == e_val):
                raise ValueError(
                    f"Inconsistent survival labels for patient {pid_str}: "
                    f"(time={prev_t}, event={prev_e}) vs (time={t_val}, event={e_val})"
                )
            r_list.append(r_val)

    out_pids = list(grouped.keys())
    out_times = np.asarray([grouped[p][0] for p in out_pids], dtype=np.float64)
    out_events = np.asarray([grouped[p][1] for p in out_pids], dtype=np.float64)
    out_risks = np.asarray([float(np.mean(grouped[p][2])) for p in out_pids], dtype=np.float64)
    return out_pids, out_times, out_events, out_risks


def sample_std(values):
    """Unbiased sample standard deviation (ddof=1) over finite values."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    if arr.size == 1:
        return 0.0
    return float(np.std(arr, ddof=1))


def _concordance(times, risks, events):
    """Vectorized Harrell's C-index with standard tie handling and NaN safety."""
    times = np.asarray(times, dtype=np.float64)
    risks = np.asarray(risks, dtype=np.float64)
    events = np.asarray(events, dtype=np.float64)
    if times.size < 2:
        return float("nan")
    if not (np.isfinite(times).all() and np.isfinite(risks).all() and np.isfinite(events).all()):
        return float("nan")
    ev = events > 0
    if not np.any(ev):
        return float("nan")
    ev_idx = np.flatnonzero(ev)
    t_i = times[ev_idx, None]
    r_i = risks[ev_idx, None]
    # Comparable pairs: i had an event, and j either survived strictly longer
    # or was censored at the exact same time t_i (standard Harrell / lifelines / sksurv).
    comparable = (t_i < times[None, :]) | ((t_i == times[None, :]) & (~ev[None, :]))
    total = float(np.sum(comparable))
    if total <= 0.0:
        return float("nan")
    concordant = float(np.sum((r_i > risks[None, :]) & comparable))
    tied = float(np.sum((r_i == risks[None, :]) & comparable))
    return (concordant + 0.5 * tied) / total
