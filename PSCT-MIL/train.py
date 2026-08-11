import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
from model import PSCTMILSurvival, cox_ph_loss, psct_mil_loss


def set_seed(seed):
    """Seed Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def patient_id(value):
    """Convert a TCGA slide/sample identifier to its case ID."""
    return "-".join(str(value).split(".")[0].split("-")[:3]).upper()


def read_table(path):
    return pd.read_csv(path, sep=None, engine="python")


def load_pathway_scores(args):
    """Aggregate gene expression into pathway-level expression scores."""
    print("Loading gene expression and pathway mapping...")
    expression = read_table(args.gene_expression)
    expression = expression.set_index(expression.columns[0])
    expression.index = expression.index.astype(str).str.upper()
    expression = expression.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    mapping = pd.read_csv(args.pathway_map, index_col=0)
    mapping.index = mapping.index.astype(str)
    mapping.columns = mapping.columns.astype(str).str.upper()
    common_genes = expression.index.intersection(mapping.columns)
    if len(common_genes) == 0:
        raise ValueError(
            "No common gene symbols were found between the expression matrix "
            "and pathway-gene map."
        )

    weights = mapping.loc[:, common_genes].apply(
        pd.to_numeric, errors="coerce"
    ).fillna(0.0)
    denominator = weights.sum(axis=1).replace(0, np.nan)
    scores = weights.dot(expression.loc[common_genes]).div(
        denominator, axis=0
    ).T.fillna(0.0)
    scores.index = [patient_id(item) for item in scores.index]
    scores = scores.groupby(level=0).mean()
    print(
        f"Pathway scores: {scores.shape[0]} patients x "
        f"{scores.shape[1]} pathways ({len(common_genes)} matched genes)"
    )
    return scores.astype(np.float32), list(common_genes)


def read_survival_splits(path, args):
    """Read one fold and enforce patient-disjoint train/val/test partitions."""
    fold = pd.read_csv(path)
    survival = pd.read_csv(args.survival_csv)
    if "slide_id" in survival:
        slide_column = "slide_id"
    elif "file_name" in survival:
        slide_column = "file_name"
    else:
        raise KeyError("Survival CSV must contain 'slide_id' or 'file_name'.")
    if "censorship" not in survival:
        raise KeyError("Survival CSV must contain 'censorship' (1=censored, 0=event).")

    survival[slide_column] = survival[slide_column].astype(str).str.replace(
        r"\.pt$", "", regex=True
    )
    lookup = {key: row for key, row in survival.set_index(slide_column).iterrows()}

    def records(column):
        output = []
        if column not in fold:
            return output
        for slide in fold[column].dropna().astype(str):
            slide = slide[:-3] if slide.endswith(".pt") else slide
            row = lookup.get(slide)
            feature_path = os.path.join(args.feat_dir, slide + ".pt")
            if row is None or not os.path.isfile(feature_path):
                continue
            time = float(row.get("survival_days", row.get("survival_months", np.nan)))
            if not np.isfinite(time) or time <= 0:
                continue
            output.append(
                {
                    "slide_id": slide,
                    "patient_id": patient_id(slide),
                    "time": time,
                    "event": 1.0 - float(row["censorship"]),
                }
            )
        return output

    train, val, test = (records(name) for name in ("train", "val", "test"))
    train_patients = {item["patient_id"] for item in train}
    val_before = len(val)
    val = [item for item in val if item["patient_id"] not in train_patients]
    val_patients = {item["patient_id"] for item in val}
    test_before = len(test)
    test = [
        item
        for item in test
        if item["patient_id"] not in train_patients
        and item["patient_id"] not in val_patients
    ]
    removed = (val_before - len(val)) + (test_before - len(test))
    if removed:
        print(f"Patient leakage guard removed {removed} overlapping slide(s).")
    print(os.path.basename(path), "train/val/test:", len(train), len(val), len(test))
    if not train or not val:
        raise ValueError(f"Empty train or validation split in {path}")
    return train, val, test


def standardize_pathways(scores, train_records):
    """Fit molecular standardization on the training partition only."""
    identifiers = [
        item["patient_id"]
        for item in train_records
        if item["patient_id"] in scores.index
    ]
    if not identifiers:
        raise ValueError("No training patients have matching gene expression.")
    training_scores = scores.loc[identifiers]
    mean = training_scores.mean()
    std = training_scores.std().replace(0, 1).fillna(1)
    standardized = ((scores - mean) / std).fillna(0).astype(np.float32)
    return standardized, mean, std


class PathwaySurvivalMILDataset(Dataset):
    def __init__(self, records, feat_dir, pathway_scores, require_pathway=True):
        self.records = records
        self.feat_dir = feat_dir
        self.pathway_scores = pathway_scores
        self.require_pathway = require_pathway

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        feature_path = os.path.join(self.feat_dir, record["slide_id"] + ".pt")
        try:
            features = torch.load(feature_path, map_location="cpu", weights_only=True)
        except TypeError:
            features = torch.load(feature_path, map_location="cpu")
        if isinstance(features, dict):
            features = features.get("features", features.get("data"))
        features = torch.as_tensor(features).float()
        if features.ndim == 3 and features.shape[0] == 1:
            features = features.squeeze(0)
        if features.ndim != 2:
            raise ValueError(
                f"Expected [instances, features] in {feature_path}, got {features.shape}."
            )

        identifier = record["patient_id"]
        present = identifier in self.pathway_scores.index
        if self.require_pathway and not present:
            raise KeyError(f"No gene expression was found for patient {identifier}.")
        pathway = (
            self.pathway_scores.loc[identifier].values
            if present
            else np.zeros(self.pathway_scores.shape[1], dtype=np.float32)
        )
        return (
            features,
            torch.as_tensor(pathway).float(),
            torch.tensor(float(present)),
            torch.tensor(record["time"]),
            torch.tensor(record["event"]),
            record["slide_id"],
        )


class EventBalancedBatchSampler:
    """Construct mini-batches containing observed and censored cases."""
    def __init__(self, records, batch_size):
        self.events = np.asarray(
            [index for index, item in enumerate(records) if item["event"] > 0], dtype=int
        )
        self.censored = np.asarray(
            [index for index, item in enumerate(records) if item["event"] <= 0], dtype=int
        )
        self.batch_size = max(2, int(batch_size))
        self.num_events = max(1, self.batch_size // 4)
        self.num_censored = self.batch_size - self.num_events
        if len(self.events) == 0 or len(self.censored) == 0:
            raise ValueError(
                "Balanced survival batches require both observed and censored cases."
            )
        self.steps = max(
            int(np.ceil(len(self.events) / self.num_events)),
            int(np.ceil(len(self.censored) / self.num_censored)),
        )

    def __len__(self):
        return self.steps

    def __iter__(self):
        events = np.resize(np.random.permutation(self.events), self.steps * self.num_events)
        censored = np.resize(
            np.random.permutation(self.censored), self.steps * self.num_censored
        )
        for step in range(self.steps):
            batch = np.concatenate(
                [
                    events[step * self.num_events:(step + 1) * self.num_events],
                    censored[step * self.num_censored:(step + 1) * self.num_censored],
                ]
            )
            np.random.shuffle(batch)
            yield batch.tolist()


def collate_list(batch):
    return batch


def concordance_index(times, risks, events):
    concordant = comparable = 0.0
    for left in range(len(times)):
        if not events[left]:
            continue
        for right in range(len(times)):
            if times[left] < times[right]:
                comparable += 1
                concordant += (risks[left] > risks[right]) + 0.5 * (
                    risks[left] == risks[right]
                )
    return concordant / comparable if comparable else float("nan")

def get_args(argv=None):
    p = argparse.ArgumentParser(description="PSCT-MIL five-fold survival training")
    p.add_argument("--feat-dir", default=os.getenv("PSCT_FEAT_DIR"))
    p.add_argument("--csv-dir", default=os.getenv("PSCT_SPLIT_DIR"))
    p.add_argument("--survival-csv", default=os.getenv("PSCT_SURVIVAL_CSV"))
    p.add_argument("--gene-expression", default=os.getenv("PSCT_GENE_EXPRESSION"))
    p.add_argument("--pathway-map", default=os.getenv("PSCT_PATHWAY_MAP"))
    p.add_argument(
        "--output-dir",
        default=os.getenv("PSCT_OUTPUT_DIR", os.path.join(HERE, "runs")),
    )
    p.add_argument("--fold-list", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--device-ids", default="0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-instances", type=int, default=10000)
    p.add_argument("--input-dim", type=int, default=1024)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--pathway-hidden-dim", type=int, default=128)
    p.add_argument("--num-prototypes", type=int, default=16)
    p.add_argument("--transport-temperature", type=float, default=0.15)
    p.add_argument("--transport-iters", type=int, default=6)
    p.add_argument("--marginal-step", type=float, default=0.25)
    p.add_argument("--direction-temperature", type=float, default=0.15)
    p.add_argument("--direction-init", type=float, default=-2.0,
                   help="Initial logit of adaptive graph direction strength")
    p.add_argument("--dropout", type=float, default=0.30)
    p.add_argument("--lambda-rank", type=float, default=0.5)
    p.add_argument("--lambda-transport", type=float, default=0.05)
    p.add_argument("--lambda-mass", type=float, default=0.05)
    p.add_argument("--lambda-entropy", type=float, default=0.001)
    p.add_argument("--lambda-diversity", type=float, default=0.01)
    p.add_argument("--lambda-dag", type=float, default=1e-3)
    p.add_argument("--lambda-graph-sparse", type=float, default=1e-4)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--test", dest="test", action="store_true")
    p.add_argument("--no-test", dest="test", action="store_false")
    p.add_argument("--plot-km", dest="plot_km", action="store_true",
                   help="Draw an out-of-fold patient-level Kaplan-Meier curve after testing")
    p.add_argument("--no-plot-km", dest="plot_km", action="store_false")
    p.add_argument("--km-risk-cutoff", choices=("fold_median", "global_median"),
                   default="fold_median",
                   help="Risk-group cutoff; fold_median is recommended for five-fold OOF predictions")
    p.add_argument("--km-xlabel", default="Survival Time (Days)")
    p.add_argument("--km-dpi", type=int, default=600)
    p.add_argument("--auc-num-times", type=int, default=20,
                   help="Number of time points used for Average time-dependent AUC")
    p.add_argument("--auc-min-quantile", type=float, default=0.10)
    p.add_argument("--auc-max-quantile", type=float, default=0.90)
    p.add_argument("--auc-times", type=float, nargs="*", default=None,
                   help="Optional explicit AUC evaluation times in survival-time units")
    p.set_defaults(test=True, require_pathway=True, plot_km=True)
    args, unknown = p.parse_known_args(argv)
    if unknown:
        print("Ignoring IDE arguments:", unknown)
    required = {
        "--feat-dir": args.feat_dir,
        "--csv-dir": args.csv_dir,
        "--survival-csv": args.survival_csv,
        "--gene-expression": args.gene_expression,
        "--pathway-map": args.pathway_map,
    }
    missing = [
        f"{name}: {path or '<not provided>'}"
        for name, path in required.items()
        if not path or not os.path.exists(path)
    ]
    if missing:
        raise FileNotFoundError(
            "Missing required inputs (pass paths or PSCT_* environment variables):\n"
            + "\n".join(missing)
        )
    return args


def make_model(args, pathway_dim, device):
    return PSCTMILSurvival(
        input_dim=args.input_dim, pathway_dim=pathway_dim,
        hidden_dim=args.hidden_dim, pathway_hidden_dim=args.pathway_hidden_dim,
        num_prototypes=args.num_prototypes,
        transport_temperature=args.transport_temperature,
        transport_iters=args.transport_iters, marginal_step=args.marginal_step,
        direction_temperature=args.direction_temperature,
        direction_init=args.direction_init, dropout=args.dropout,
    ).to(device)


def sample_bag(x, maximum, training):
    if maximum <= 0 or len(x) <= maximum:
        return x
    index = (torch.randperm(len(x))[:maximum] if training else
             torch.linspace(0, len(x) - 1, maximum).long())
    return x[index]


def forward_batch(model, batch, args, device, training):
    risks, times, events, aux = [], [], [], []
    for x, pathway, _, time, event, _ in batch:
        x = sample_bag(x, args.max_instances, training).to(device)
        risk, item_aux = model(x, pathway.to(device), return_aux=True)
        risks.append(risk); times.append(time.view(1).to(device)); events.append(event.view(1).to(device)); aux.append(item_aux)
    return torch.cat(risks), torch.cat(times), torch.cat(events), aux


def loss_kwargs(args):
    names = ["lambda_rank", "lambda_transport", "lambda_mass", "lambda_entropy", "lambda_diversity",
             "lambda_dag", "lambda_graph_sparse"]
    return {name: getattr(args, name) for name in names}


def train_epoch(fold, epoch, model, loader, optimizer, args, device):
    model.train(); losses=[]; times=[]; risks=[]; events=[]; gates=[]
    bar = tqdm(loader, desc=f"PSCT Fold {fold} | Epoch {epoch+1}/{args.epochs}", unit="batch", dynamic_ncols=True)
    for batch in bar:
        optimizer.zero_grad(set_to_none=True)
        risk, time, event, aux = forward_batch(model, batch, args, device, True)
        loss, stats = psct_mil_loss(risk, time, event, aux, **loss_kwargs(args))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss: {stats}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach())); times += time.detach().cpu().tolist()
        risks += risk.detach().cpu().tolist(); events += event.detach().cpu().tolist()
        gates += [float(x["graph_direction_gate"].detach()) for x in aux]
        bar.set_postfix(loss=f"{np.mean(losses):.4f}", rank=f"{stats['rank']:.3f}",
                        active=f"{stats['active_fraction']:.2f}", direction=f"{np.mean(gates):.3f}")
    return float(np.mean(losses)), concordance_index(times, risks, events)


@torch.no_grad()
def evaluate(fold, model, loader, args, device, name, return_predictions=False):
    model.eval(); times=[]; risks=[]; events=[]; active=[]; gates=[]; slide_ids=[]
    bar = tqdm(loader, desc=f"PSCT Fold {fold} | {name}", unit="batch", dynamic_ncols=True)
    for batch in bar:
        if return_predictions:
            slide_ids += [str(item[-1]) for item in batch]
        risk, time, event, aux = forward_batch(model, batch, args, device, False)
        times += time.cpu().tolist(); risks += risk.cpu().tolist(); events += event.cpu().tolist()
        active += [float((x["prototype_mass"] > 1e-8).float().mean()) for x in aux]
        gates += [float(x["graph_direction_gate"]) for x in aux]
        bar.set_postfix(samples=len(risks), active=f"{np.mean(active):.2f}",
                        direction=f"{np.mean(gates):.3f}")
    t, r, e = map(torch.tensor, (times, risks, events))
    loss = float(cox_ph_loss(r, t, e)); cidx = concordance_index(times, risks, events)
    print(f"PSCT Fold {fold} {name}: global Cox={loss:.4f}, C-index={cidx:.4f}, "
          f"risk std={np.std(risks):.4f}, active={np.mean(active):.3f}, "
          f"direction={np.mean(gates):.3f}")
    if return_predictions:
        predictions = [
            {
                "fold": fold, "slide_id": slide_id,
                "patient_id": patient_id(slide_id),
                "survival_time_days": float(time), "event": int(event),
                "censorship": 1 - int(event), "predicted_risk": float(risk),
            }
            for slide_id, time, event, risk in zip(slide_ids, times, events, risks)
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
    """Kaplan-Meier estimate of the training-fold censoring distribution."""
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


def compute_time_dependent_auc(fold, train_records, test_predictions, args):
    """Compute IPCW cumulative/dynamic AUC and its average across valid times."""
    train = _patient_level_survival_records(train_records)
    test = _patient_level_auc_predictions(test_predictions)
    train_times = train["time"].to_numpy(dtype=float)
    train_events = train["event"].to_numpy(dtype=int)
    test_times = test["time"].to_numpy(dtype=float)
    test_events = test["event"].to_numpy(dtype=int)
    test_risks = test["risk"].to_numpy(dtype=float)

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



def _patient_level_oof_predictions(predictions, cutoff_strategy):
    """Aggregate slides to patients and define risk groups without using outcomes."""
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

    if cutoff_strategy == "fold_median":
        patients["risk_cutoff"] = patients.groupby("fold")["predicted_risk"].transform("median")
    else:
        patients["risk_cutoff"] = float(patients["predicted_risk"].median())
    patients["risk_group"] = np.where(
        patients["predicted_risk"] > patients["risk_cutoff"], "High risk", "Low risk"
    )

    # Degenerate tied risks are rare, but fall back to a deterministic half split.
    for fold, index in patients.groupby("fold").groups.items():
        if patients.loc[index, "risk_group"].nunique() < 2:
            ordered = patients.loc[index].sort_values(
                ["predicted_risk", "patient_id"], kind="mergesort"
            ).index.to_numpy()
            split = max(1, len(ordered) // 2)
            patients.loc[ordered[:split], "risk_group"] = "Low risk"
            patients.loc[ordered[split:], "risk_group"] = "High risk"
    return patients


def plot_km_analysis(predictions, output_dir, args):
    """Draw a publication-ready patient-level KM curve for every test fold."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.ticker import MaxNLocator
        from lifelines import CoxPHFitter, KaplanMeierFitter
        from lifelines.statistics import logrank_test
    except ImportError as error:
        raise ImportError(
            "KM analysis requires matplotlib and lifelines. "
            "Install them with: pip install matplotlib lifelines"
        ) from error

    patients = _patient_level_oof_predictions(predictions, args.km_risk_cutoff)
    # Okabe-Ito color-blind-safe palette.
    colors = {"High risk": "#D55E00", "Low risk": "#0072B2"}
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
    for fold_value in sorted(patients["fold"].unique()):
        fold = int(fold_value)
        fold_patients = patients[patients["fold"] == fold].copy()
        high = fold_patients[fold_patients["risk_group"] == "High risk"].copy()
        low = fold_patients[fold_patients["risk_group"] == "Low risk"].copy()
        if high.empty or low.empty:
            raise ValueError(f"Fold {fold} requires non-empty high- and low-risk groups")

        logrank = logrank_test(
            high["survival_time_days"], low["survival_time_days"],
            event_observed_A=high["event"], event_observed_B=low["event"],
        )

        cox_data = fold_patients[
            ["survival_time_days", "event", "risk_group"]
        ].copy()
        cox_data["risk_group"] = (cox_data["risk_group"] == "High risk").astype(int)
        cox_model = "Within-fold Cox PH"
        cox_error = ""
        try:
            cph = CoxPHFitter(penalizer=1e-8)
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
            print(f"Warning: Fold {fold} Cox HR could not be estimated:", error)

        fig = plt.figure(figsize=(7.25, 6.1), facecolor="white")
        grid = fig.add_gridspec(
            2, 1, height_ratios=(4.8, 1.05), hspace=0.035
        )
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

        max_time = float(fold_patients["survival_time_days"].max())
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
            0.0, 1.045, f"Fold {fold}", transform=ax.transAxes,
            fontsize=12, fontweight="semibold", ha="left", va="bottom"
        )

        legend_handles = [
            Line2D(
                [0], [0], color=colors["High risk"], lw=2.15,
                label=f"High risk (n={len(high)})"
            ),
            Line2D(
                [0], [0], color=colors["Low risk"], lw=2.15,
                label=f"Low risk (n={len(low)})"
            ),
        ]
        legend = ax.legend(
            handles=legend_handles, title="Risk group", loc="upper right",
            frameon=False, handlelength=2.4, handletextpad=0.65,
            borderaxespad=0.4
        )
        legend._legend_box.align = "left"
        legend.get_title().set_fontsize(9.5)
        legend.get_title().set_fontweight("semibold")

        p_text = (
            "<0.001" if float(logrank.p_value) < 0.001
            else f"= {float(logrank.p_value):.3f}"
        )
        if np.isfinite(hazard_ratio):
            hr_text = (
                f"HR = {hazard_ratio:.2f} "
                f"(95% CI, {hr_ci_lower:.2f}-{hr_ci_upper:.2f})"
            )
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

        # A dedicated risk-table axis gives stable spacing in PNG/PDF/SVG.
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
        risk_ax.text(
            label_x, 0.84, "Number at risk", transform=risk_ax.transAxes,
            ha="right", va="center", fontsize=9.5, fontweight="semibold",
            clip_on=False
        )
        risk_ax.text(
            label_x, 0.51, "High risk", transform=risk_ax.transAxes,
            ha="right", va="center", fontsize=9.3,
            color=colors["High risk"], clip_on=False
        )
        risk_ax.text(
            label_x, 0.17, "Low risk", transform=risk_ax.transAxes,
            ha="right", va="center", fontsize=9.3,
            color=colors["Low risk"], clip_on=False
        )
        for time_point in tick_times:
            high_count = int(
                (high["survival_time_days"] >= time_point).sum()
            )
            low_count = int(
                (low["survival_time_days"] >= time_point).sum()
            )
            risk_ax.text(
                time_point, 0.51, str(high_count), ha="center", va="center",
                fontsize=9.2, color="#3B3B3B"
            )
            risk_ax.text(
                time_point, 0.17, str(low_count), ha="center", va="center",
                fontsize=9.2, color="#3B3B3B"
            )
            at_risk_rows.append({
                "fold": fold,
                "time_days": time_point,
                "high_risk_at_risk": high_count,
                "low_risk_at_risk": low_count,
            })

        fig.subplots_adjust(left=0.17, right=0.975, top=0.92, bottom=0.12)
        png_path = os.path.join(output_dir, f"psct_mil_km_curve_fold_{fold}.png")
        pdf_path = os.path.join(output_dir, f"psct_mil_km_curve_fold_{fold}.pdf")
        svg_path = os.path.join(output_dir, f"psct_mil_km_curve_fold_{fold}.svg")
        tiff_path = os.path.join(output_dir, f"psct_mil_km_curve_fold_{fold}.tiff")
        save_options = {"bbox_inches": "tight", "facecolor": "white"}
        fig.savefig(png_path, dpi=args.km_dpi, **save_options)
        fig.savefig(pdf_path, **save_options)
        fig.savefig(svg_path, **save_options)
        fig.savefig(
            tiff_path, dpi=args.km_dpi,
            pil_kwargs={"compression": "tiff_lzw"}, **save_options
        )
        plt.close(fig)

        statistics_rows.append({
            "analysis": f"Fold {fold} patient-level test KM",
            "fold": fold,
            "cutoff_strategy": args.km_risk_cutoff,
            "risk_cutoff": float(fold_patients["risk_cutoff"].iloc[0]),
            "n_patients": int(len(fold_patients)),
            "n_events": int(fold_patients["event"].sum()),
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
        })
        print(
            f"PSCT-MIL Fold {fold} KM: log-rank p={float(logrank.p_value):.4g}, "
            f"HR={hazard_ratio:.3f} (95% CI {hr_ci_lower:.3f}-{hr_ci_upper:.3f})"
        )
        print(f"Fold {fold} KM curves saved to:", png_path, pdf_path, svg_path, tiff_path)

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
        mean_row, std_row = {"fold": "Mean"}, {"fold": "Std"}
        mean_row.update(summary[numeric].mean(numeric_only=True).to_dict())
        std_row.update(summary[numeric].std(ddof=0, numeric_only=True).to_dict())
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


def main():
    args = get_args(); set_seed(args.seed)
    device_id = str(args.device_ids).split(",")[0]
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    os.makedirs(args.output_dir, exist_ok=True)
    scores_raw, genes = load_pathway_scores(args)
    results = []
    test_predictions_by_fold = {}
    time_dependent_auc_rows = []
    for fold in args.fold_list:
        train_rec, val_rec, test_rec = read_survival_splits(os.path.join(args.csv_dir, f"fold_{fold}.csv"), args)
        scores, mean, std = standardize_pathways(scores_raw, train_rec)
        test_loader = None
        if args.test:
            test_set = PathwaySurvivalMILDataset(test_rec, args.feat_dir, scores, True)
            test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_list)
        train_set = PathwaySurvivalMILDataset(train_rec, args.feat_dir, scores, True)
        val_set = PathwaySurvivalMILDataset(val_rec, args.feat_dir, scores, True)



        sampler = EventBalancedBatchSampler(train_rec, args.batch_size)




        train_loader = DataLoader(train_set, batch_sampler=sampler, num_workers=0, collate_fn=collate_list)
        val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_list)



        model = make_model(args, scores.shape[1], device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        checkpoint = os.path.join(args.output_dir, f"psct_mil_fold_{fold}.pth")
        np.savez(os.path.join(args.output_dir, f"psct_mil_fold_{fold}_pathway_meta.npz"),
                 pathways=np.asarray(scores.columns), common_genes=np.asarray(genes),
                 pathway_mean=mean.to_numpy(), pathway_std=std.to_numpy())
        if args.overwrite or not os.path.exists(checkpoint):
            best, bad = -float("inf"), 0
            for epoch in range(args.epochs):
                train_loss, train_cidx = train_epoch(fold, epoch, model, train_loader, optimizer, args, device)
                val_loss, val_cidx, _ = evaluate(fold, model, val_loader, args, device, "Val")
                print(f"Epoch {epoch+1}: train-online C-index={train_cidx:.4f}, val C-index={val_cidx:.4f}")
                if np.isfinite(val_cidx) and val_cidx > best:
                    best, bad = val_cidx, 0; torch.save(model.state_dict(), checkpoint)
                else:
                    bad += 1


                if bad >= args.patience:
                    print(f"Early stopping at epoch {epoch+1}; best val C-index={best:.4f}"); break
        else:
            print("Using existing checkpoint:", checkpoint)
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        val_loss, val_cidx, direction_gate = evaluate(
            fold, model, val_loader, args, device, "Val(best)")
        row = {"fold": fold, "val_loss": val_loss, "val_cindex": val_cidx,
               "direction_gate": direction_gate}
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
        print(f"PSCT-MIL 5-fold Test C-index: {np.nanmean(values):.4f} +/- {np.nanstd(values):.4f}")
    auc_values = [
        x.get("test_average_auc", np.nan) for x in results
        if np.isfinite(x.get("test_average_auc", np.nan))
    ]
    if auc_values:
        print(
            f"PSCT-MIL 5-fold Test Average time-dependent AUC: "
            f"{np.mean(auc_values):.4f} +/- {np.std(auc_values):.4f}"
        )
    if test_predictions_by_fold and args.plot_km:
        km_statistics, km_patients, km_at_risk = plot_km_analysis(
            test_predictions_by_fold, args.output_dir, args
        )
        save_test_results_excel(
            args.output_dir, results, test_predictions_by_fold,
            km_statistics=km_statistics, km_patients=km_patients,
            km_at_risk=km_at_risk,
            time_dependent_auc=pd.DataFrame(time_dependent_auc_rows),
        )


if __name__ == "__main__":
    main()
