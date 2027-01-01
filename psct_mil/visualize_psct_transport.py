"""Generate spatial prototype-transport interpretation figures for PSCT-MIL.

The native explanatory object of PSCT-MIL is the sparse patch-to-prototype
transport plan. Accordingly, these figures visualize pathway-conditioned
prototype assignments rather than claiming direct pathway-to-patch attention.

Outputs
-------
1. same_prototypes_across_cases.{png,pdf}
2. one folder per active prototype with a heatmap and separate patches
3. prototype_activation_summary.csv
4. top_patch_assignments.csv
5. pathway_driver_sensitivity.csv
6. visualization_metadata.json
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import textwrap
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

import train as psct_train
import survival_data as data


# Local LUAD UNI v2 layout, matching train.py (1536-dimensional patch features).
DEFAULT_DATA_ROOT = Path("data")
DEFAULT_FEATURE_DIR = DEFAULT_DATA_ROOT / "TCGA" / "GBMLGG" / "uni2_h"
DEFAULT_WSI_DIR = DEFAULT_DATA_ROOT / "WSI" / "GBMLGG"
DEFAULT_METADATA_ROOT = DEFAULT_DATA_ROOT
DEFAULT_SPLIT_DIR = DEFAULT_METADATA_ROOT / "splits" / "GBMLGG"
DEFAULT_SURVIVAL_CSV = DEFAULT_METADATA_ROOT / "clinical" / "GBMLGG.csv"
DEFAULT_GENE_EXPRESSION = DEFAULT_METADATA_ROOT / "gene" / "GBMLGG.csv"
DEFAULT_PATHWAY_MAP = DEFAULT_METADATA_ROOT / "gene" / "kegg_pathway_gene_map.csv"
DEFAULT_RUN_DIR = Path("runs") / "GBMLGG"


def get_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Spatial prototype-transport interpretation for trained PSCT-MIL"
    )
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-cases", type=int, default=5)
    parser.add_argument("--selection-pool", type=int, default=8)
    parser.add_argument("--num-prototypes", type=int, default=6,
                        help="Maximum prototypes displayed per figure")
    parser.add_argument("--top-patches", type=int, default=4)
    parser.add_argument("--min-patch-distance", type=float, default=4.0,
                        help="Minimum separation measured in patch widths")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--max-thumbnail-dim", type=int, default=900)
    parser.add_argument("--heatmap-alpha", type=float, default=0.68)
    parser.add_argument("--heatmap-sigma", type=float, default=1.25)
    parser.add_argument("--heatmap-smooth-factor", type=float, default=0.5,
                        help="Gaussian sigma relative to the projected patch size")
    parser.add_argument(
        "--heatmap-style", choices=("native", "gaussian"), default="native",
        help="Heatmap reconstruction style; 'gaussian' uses density-normalized Gaussian interpolation",
    )
    parser.add_argument("--box-scale", type=float, default=1.0,
                        help="Scale of numbered boxes relative to the true patch footprint")
    parser.add_argument("--patch-size", type=int, default=0,
                        help="Override extracted patch size; 0 reads HDF5 metadata (LUAD: 256 pixels)")
    parser.add_argument("--no-pathway-drivers", action="store_true")
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="all",
                        help="Dataset partition to export; default exports every aligned slide")
    parser.add_argument("--limit", type=int, default=0,
                        help="Optional maximum number of slides; 0 processes all")
    parser.add_argument(
        "--slide-id", default="",
        help="Optional exact slide ID (or unique prefix) for a single-slide export",
    )
    parser.add_argument(
        "--prototype", type=int, default=0,
        help="Optional 1-based prototype ID; 0 automatically selects active prototypes",
    )
    parser.add_argument("--overwrite", action="store_true",
                        help="Regenerate slide folders that already contain metadata")
    parser.add_argument("--with-pathway-drivers", action="store_true",
                        help="Run 186 pathway occlusions for every slide (very slow)")
    parser.add_argument("--save-overview", action="store_true",
                        help="Also save a WSI-plus-prototype overview for every slide")
    parser.add_argument("--save-pdf", action="store_true",
                        help="Also save PDF copies; PNG is always saved")

    parser.add_argument("--features-on-server", action="store_true", help="Skip local feature/coordinate path checks for the remote inference bridge.")
    parser.add_argument("--feat-dir", type=Path,
                        default=DEFAULT_FEATURE_DIR)
    parser.add_argument("--h5-dir", type=Path,
                        default=DEFAULT_FEATURE_DIR,
                        help="Coordinate HDF5 directory; LUAD features already contain coords")
    parser.add_argument("--stitch-dir", type=Path,
                        default=DEFAULT_DATA_ROOT / "thumbnails",
                        help="Directory with slide thumbnails or stitched overviews")
    parser.add_argument("--wsi-dir", type=Path, default=DEFAULT_WSI_DIR,
                        help="Original WSI root, searched recursively; raw WSI is required for patch export")
    parser.add_argument("--csv-dir", type=Path,
                        default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--survival-csv", type=Path,
                        default=DEFAULT_SURVIVAL_CSV)
    parser.add_argument("--gene-expression", type=Path,
                        default=DEFAULT_GENE_EXPRESSION)
    parser.add_argument("--pathway-map", type=Path,
                        default=DEFAULT_PATHWAY_MAP)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument(
        "--output-dir", type=Path,
        default=None,
    )
    args = parser.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = args.checkpoint_dir / "transport_interpretability_wsi"
    required = [
        args.wsi_dir, args.csv_dir, args.survival_csv, args.gene_expression, args.pathway_map,
        args.checkpoint_dir / f"psct_mil_fold_{args.fold}.pth",
        args.checkpoint_dir / f"psct_mil_fold_{args.fold}_pathway_meta.npz",
    ]
    if not args.features_on_server:
        required.extend([args.feat_dir, args.h5_dir])
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        message = "Missing required PSCT-MIL visualization inputs:\n" + "\n".join(missing)
        if not (args.checkpoint_dir / f"psct_mil_fold_{args.fold}.pth").exists():
            message += (f"\n\nFold {args.fold} has no saved PSCT checkpoint yet. "
                        "Run this script again after training has saved the checkpoint.")
        raise FileNotFoundError(message)
    return args


def configure_style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def load_torch_features(path: Path) -> torch.Tensor:
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if isinstance(value, dict):
        value = value.get("features", value.get("data", value))
    if isinstance(value, np.ndarray):
        value = torch.from_numpy(value)
    value = torch.as_tensor(value).float()
    if value.ndim == 3 and value.shape[0] == 1:
        value = value.squeeze(0)
    if value.ndim != 2:
        raise ValueError(f"Expected [N,D] features in {path}, got {tuple(value.shape)}")
    return value


def feature_path(stem: str, args) -> Path:
    # Match the training Dataset's HDF5-first precedence.
    for suffix in (".h5", ".pt"):
        candidate = args.feat_dir / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No .h5/.pt features for {stem} under {args.feat_dir}")


def geometry_path(stem: str, args) -> Path:
    for suffix in (".h5", "_patches.h5"):
        candidate = args.h5_dir / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No coordinate HDF5 for {stem} under {args.h5_dir}")


def load_slide_features(stem: str, args) -> torch.Tensor:
    path = feature_path(stem, args)
    if path.suffix.lower() == ".pt":
        return load_torch_features(path)
    with h5py.File(path, "r") as handle:
        if "features" not in handle:
            raise ValueError(f"HDF5 file has no 'features' dataset: {path}")
        value = torch.from_numpy(handle["features"][:]).float()
    if value.ndim != 2 or value.shape[0] == 0:
        raise ValueError(f"Expected nonempty [N,D] features in {path}, got {tuple(value.shape)}")
    return value


def load_geometry(
    h5_path: Path, patch_size_override: int
) -> Tuple[np.ndarray, np.ndarray, int, int, np.ndarray]:
    with h5py.File(h5_path, "r") as handle:
        coords = np.asarray(handle["coords"][:], dtype=np.int64)
        attrs = dict(handle["coords"].attrs)

    if coords.ndim != 2 or coords.shape[1] != 2 or not len(coords):
        raise ValueError(f"Expected nonempty [N,2] coordinates in {h5_path}, got {coords.shape}")

    patch_size = int(patch_size_override) if patch_size_override > 0 else int(
        attrs.get("patch_size", 256)
    )
    if "level0_width" in attrs and "level0_height" in attrs:
        # TRIDENT records level-0 coordinates and the patch footprint explicitly.
        level0_dim = np.asarray([attrs["level0_width"], attrs["level0_height"]], dtype=np.int64)
        stored_patch_size = float(attrs.get("patch_size", 256))
        if "patch_size_level0" in attrs:
            scale = float(attrs["patch_size_level0"]) / stored_patch_size
        else:
            scale = float(attrs.get("level0_magnification", 1.0)) / float(
                attrs.get("target_magnification", attrs.get("level0_magnification", 1.0)))
        patch_extent = np.repeat(float(patch_size) * scale, 2)
        return coords, level0_dim, patch_size, 0, patch_extent
    stored_dim = np.asarray(
        attrs.get(
            "level_dim",
            attrs.get("downsampled_level_dim", coords.max(0) + patch_size),
        ),
        dtype=np.float64,
    )
    downsample = np.asarray(attrs.get("downsample", [1.0, 1.0]), dtype=np.float64)
    if downsample.size == 1:
        downsample = np.repeat(downsample, 2)
    downsample = downsample[:2]

    # CLAM stores patch coordinates in level-0 space, whereas level_dim is
    # commonly recorded at patch_level. Convert both the slide dimensions and
    # patch footprint to level-0 before drawing spatial overlays.
    coordinate_extent = coords.max(axis=0).astype(np.float64) + patch_size
    if np.any(coordinate_extent > stored_dim * 1.05):
        level0_dim = np.rint(stored_dim * downsample).astype(np.int64)
    else:
        level0_dim = np.rint(stored_dim).astype(np.int64)
        downsample = np.ones(2, dtype=np.float64)
    level0_dim = np.maximum(level0_dim, np.ceil(coordinate_extent).astype(np.int64))
    patch_extent = np.asarray([patch_size, patch_size], dtype=np.float64) * downsample
    patch_level = int(attrs.get("patch_level", 0))
    return coords, level0_dim, patch_size, patch_level, patch_extent


def load_thumbnail(path: Path, maximum: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    if maximum > 0 and max(image.size) > maximum:
        scale = maximum / float(max(image.size))
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            getattr(Image, "Resampling", Image).LANCZOS,
        )
    return image


def load_case_thumbnail(case: dict, args, maximum: int) -> Image.Image:
    """Build overview backgrounds directly from the matching original WSI."""
    import openslide
    wsi_path = find_wsi(case["slide_id"], args.wsi_dir)
    if wsi_path is None:
        raise FileNotFoundError(f"Original WSI not found for {case['slide_id']} under {args.wsi_dir}")
    with openslide.OpenSlide(str(wsi_path)) as slide:
        size = (maximum, maximum) if maximum > 0 else (1000, 1000)
        return slide.get_thumbnail(size).convert("RGB")


def prepare_train_args(args):
    train_args = psct_train.get_args([
        "--feat-dir", str(args.feat_dir), "--csv-dir", str(args.csv_dir),
        "--survival-csv", str(args.survival_csv), "--gene-expression", str(args.gene_expression),
        "--pathway-map", str(args.pathway_map), "--output-dir", str(args.checkpoint_dir),
        "--fold-list", str(args.fold),
    ])
    train_args.max_instances = 0
    return train_args


def load_fold_context(args, train_args):
    fold_csv = args.csv_dir / f"fold_{args.fold}.csv"
    train_records, val_records, test_records = data.read_survival_splits(str(fold_csv), train_args)
    expr_raw, pathway_mask, pathways, genes = data.load_gene_expression_and_mask(train_args)
    train_records, val_records, test_records = psct_train.filter_splits_by_pathway(
        (train_records, val_records, test_records), expr_raw, fold=args.fold,
        missing_pathway=train_args.missing_pathway, require_test=False,
    )
    meta_path = args.checkpoint_dir / f"psct_mil_fold_{args.fold}_pathway_meta.npz"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing training normalization metadata: {meta_path}")
    with np.load(meta_path, allow_pickle=True) as meta:
        saved_pathways = [str(x) for x in meta["pathways"]]
        if saved_pathways != list(pathways):
            raise ValueError("Current pathway order differs from checkpoint metadata")
        if [str(x) for x in meta["common_genes"]] != list(genes):
            raise ValueError("Current expression/pathway gene order differs from training metadata")
        if "gene_mean" not in meta or "gene_std" not in meta:
            raise KeyError(
                f"Expected gene_mean/gene_std in {meta_path} (found keys: {list(meta.files)})"
            )
        mean_values = np.asarray(meta["gene_mean"], dtype=np.float64).copy()
        std_values = np.asarray(meta["gene_std"], dtype=np.float64).copy()
        if "pathway_mask" in meta:
            pathway_mask = np.asarray(meta["pathway_mask"], dtype=np.float32).copy()
    if (mean_values.shape != (len(genes),) or std_values.shape != mean_values.shape
            or not np.isfinite(mean_values).all() or not np.isfinite(std_values).all()
            or np.any(std_values <= 0)):
        raise ValueError(f"Invalid saved gene normalization in {meta_path}")
    mean = data.pd.Series(mean_values, index=genes)
    std = data.pd.Series(std_values, index=genes)
    expr_z = ((expr_raw - mean) / std).fillna(0.0).astype(np.float32)
    return train_records, val_records, test_records, expr_z, pathway_mask, list(pathways), genes, mean, std


def load_model(args, train_args, pathway_dim: int, device: torch.device, pathway_mask: Optional[np.ndarray] = None):
    checkpoint = args.checkpoint_dir / f"psct_mil_fold_{args.fold}.pth"
    try:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(checkpoint, map_location=device)

    required_keys = {
        "base_anchors", "instance_encoder.0.weight",
        "pathway_encoder.2.weight",
    }
    missing_keys = sorted(required_keys.difference(state))
    if missing_keys:
        raise ValueError(
            f"{checkpoint} is not a compatible PSCT-MIL checkpoint; missing keys: "
            + ", ".join(missing_keys)
        )
    anchors = state["base_anchors"]
    train_args.num_prototypes = int(anchors.shape[0])
    train_args.hidden_dim = int(anchors.shape[1])
    train_args.input_dim = int(state["instance_encoder.0.weight"].numel())
    train_args.pathway_hidden_dim = int(state["pathway_encoder.2.weight"].shape[0])
    if int(state["pathway_encoder.2.weight"].shape[1]) != pathway_dim:
        raise ValueError("Checkpoint pathway width differs from the saved pathway metadata")
    if "ppa_z.weight" in state:
        train_args.adapter_rank = int(state["ppa_z.weight"].shape[0])
    if pathway_mask is None and "pathway_mask" in state:
        pathway_mask = state["pathway_mask"].detach().cpu().numpy().astype(np.float32)
    config_path = args.checkpoint_dir / f"psct_mil_fold_{args.fold}_config.json"
    if config_path.is_file():
        saved_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        for key in (
            "adapter_rank", "ppa_scale", "use_dustbin", "dustbin_offset_init",
            "transport_temperature", "transport_iters", "marginal_step",
            "marginal_relax", "direction_temperature", "direction_init",
            "dropout", "gene_dropout", "patch_dropout", "morph_init",
            "unsigned_pathway_mean",
        ):
            if key in saved_cfg and hasattr(train_args, key):
                setattr(train_args, key, saved_cfg[key])
        print(f"Loaded model hyperparameters from {config_path.name}")
    model = psct_train.make_model(train_args, pathway_dim, device, pathway_mask=pathway_mask)
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"Loaded checkpoint: input_dim={train_args.input_dim}, hidden_dim={train_args.hidden_dim}, "
          f"prototypes={train_args.num_prototypes}, pathways={pathway_dim}")
    return model


def valid_records(records, args) -> List[dict]:
    result = []
    missing_wsi = []
    for record in records:
        stem = str(record["slide_id"])
        try:
            feature_path(stem, args)
            geometry_path(stem, args)
        except FileNotFoundError:
            continue
        if find_wsi(stem, args.wsi_dir) is None:
            missing_wsi.append(stem)
            continue
        result.append(record)
    if missing_wsi:
        print(f"Original WSI missing for {len(missing_wsi)} slide(s); excluded: "
              + ", ".join(missing_wsi[:10]))
    print(f"Aligned feature/coordinate/original-WSI slides: {len(result)}/{len(records)}")
    return result


def pathway_for_record(record: dict, scores) -> torch.Tensor:
    patient = str(record.get("patient_id", data._patient_id(record["slide_id"])))
    if patient not in scores.index:
        raise KeyError(f"No standardized pathway profile for {patient}")
    # copy=True guarantees writable storage and avoids PyTorch's warning about
    # tensors backed by a read-only pandas/NumPy view.
    values = scores.loc[patient].to_numpy(dtype=np.float32, copy=True)
    return torch.from_numpy(values)


@torch.inference_mode()
def infer_record(model, record, pathway, args, device) -> dict:
    stem = str(record["slide_id"])
    features = load_slide_features(stem, args)
    coords, level_dim, patch_size, patch_level, patch_extent = load_geometry(
        geometry_path(stem, args), args.patch_size
    )
    if len(features) != len(coords):
        raise ValueError(
            f"Feature/coordinate mismatch for {stem}: {len(features)} vs {len(coords)}"
        )
    expected_dim = int(model.input_dim)
    if features.shape[1] != expected_dim:
        raise ValueError(f"Feature width for {stem} is {features.shape[1]}, "
                         f"but the checkpoint expects {expected_dim}")
    x = features.to(device, non_blocking=True)
    risk, aux = model(x, pathway.to(device), return_aux=True, compute_intervention=True)
    n = len(features)
    result = {
        "record": record,
        "slide_id": stem,
        "patient_id": str(record.get("patient_id", data._patient_id(stem))),
        "risk": float(risk.detach().cpu()),
        "coords": coords,
        "level_dim": level_dim,
        "patch_size": patch_size,
        "patch_level": patch_level,
        "patch_extent": patch_extent,
        "assignments": (aux["transport_plan"] * float(n)).detach().cpu().numpy(),
        "mass": aux["prototype_mass"].detach().cpu().numpy(),
        "prior": aux["pathway_prior"].detach().cpu().numpy(),
        "weight": aux["prototype_weight"].detach().cpu().numpy(),
        "causal_effect": aux["causal_effect"].detach().cpu().numpy(),
        "pathway": pathway.detach().cpu().numpy(),
        "num_patches": n,
    }
    del features, x, risk, aux
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def normalize_rows(values: np.ndarray) -> np.ndarray:
    scale = np.maximum(np.abs(values).sum(axis=1, keepdims=True), 1e-8)
    return np.abs(values) / scale


def choose_global_prototypes(cases: Sequence[dict], number: int) -> np.ndarray:
    mass = np.stack([case["mass"] for case in cases])
    weight = np.stack([case["weight"] for case in cases])
    effects = np.stack([case["causal_effect"] for case in cases])
    effect_norm = normalize_rows(effects)
    score = mass.mean(0) + weight.mean(0) + effect_norm.mean(0)
    return np.argsort(score)[::-1][: min(number, score.size)]


def choose_diverse_cases(cases: Sequence[dict], prototypes: np.ndarray, number: int) -> List[dict]:
    number = min(number, len(cases))
    matrix = np.stack([case["mass"][prototypes] for case in cases])
    if len(cases) <= number:
        return list(cases)
    selected = [int(np.argmax(np.linalg.norm(matrix - matrix.mean(0), axis=1)))]
    while len(selected) < number:
        remaining = [index for index in range(len(cases)) if index not in selected]
        distance = []
        for index in remaining:
            distance.append(min(np.linalg.norm(matrix[index] - matrix[j]) for j in selected))
        selected.append(remaining[int(np.argmax(distance))])
    return [cases[index] for index in selected]


def choose_reference_case(cases: Sequence[dict]) -> dict:
    scores = []
    for case in cases:
        active = case["mass"] > 1e-8
        entropy = -np.sum(case["mass"] * np.log(np.maximum(case["mass"], 1e-8)))
        scores.append(float(active.sum()) + 0.1 * float(entropy))
    return cases[int(np.argmax(scores))]


def choose_reference_prototypes(case: dict, number: int) -> np.ndarray:
    active = np.flatnonzero(case["mass"] > 1e-8)
    if active.size == 0:
        active = np.arange(case["mass"].size)
    effects = np.abs(case["causal_effect"])
    effects = effects / max(float(effects.sum()), 1e-8)
    score = case["mass"] + case["weight"] + effects
    active = active[np.argsort(score[active])[::-1]]
    return active[: min(number, len(active))]


def make_heatmap(case: dict, prototype: int, image: Image.Image,
                 sigma: float, smooth_factor: float,
                 style: str = "native") -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate patch scores into a smooth field without patch-grid boxes."""
    width, height = image.size
    level_width, level_height = map(float, case["level_dim"])
    sx, sy = width / level_width, height / level_height
    coords = case["coords"]
    patch_extent = np.asarray(case["patch_extent"], dtype=np.float64)
    score = case["assignments"][:, prototype].astype(np.float32)

    x = np.clip(
        np.rint((coords[:, 0] + patch_extent[0] / 2.0) * sx).astype(int),
        0, width - 1,
    )
    y = np.clip(
        np.rint((coords[:, 1] + patch_extent[1] / 2.0) * sy).astype(int),
        0, height - 1,
    )
    seeds = np.zeros((height, width), dtype=np.float32)
    occupied = np.zeros((height, width), dtype=bool)
    np.maximum.at(seeds, (y, x), score)
    occupied[y, x] = True

    # Assign every nearby pixel the score of its nearest sampled patch, then
    # smooth the complete field. This removes visible patch-cell boundaries.
    distance, nearest = distance_transform_edt(
        ~occupied, return_distances=True, return_indices=True
    )
    heat = seeds[nearest[0], nearest[1]]

    footprint_x = max(1.0, float(patch_extent[0] * sx))
    footprint_y = max(1.0, float(patch_extent[1] * sy))

    if style == "gaussian":
        # Gaussian-kernel regression converts sampled patch scores into a
        # continuous field while correcting for local sampling density.
        weighted = np.zeros((height, width), dtype=np.float32)
        density = np.zeros((height, width), dtype=np.float32)
        np.add.at(weighted, (y, x), score)
        np.add.at(density, (y, x), 1.0)
        sigma_x = max(float(sigma), 1.35 * float(smooth_factor) * footprint_x)
        sigma_y = max(float(sigma), 1.35 * float(smooth_factor) * footprint_y)
        weighted = gaussian_filter(
            weighted, sigma=(sigma_y, sigma_x), mode="constant", truncate=4.0
        )
        density = gaussian_filter(
            density, sigma=(sigma_y, sigma_x), mode="constant", truncate=4.0
        )
        heat = np.divide(
            weighted, density, out=np.zeros_like(weighted), where=density > 1e-8
        )
        positive_density = density[density > 0]
        density_scale = max(
            float(np.percentile(positive_density, 92.0)), 1e-8
        )
        alpha = np.clip(density / density_scale, 0.0, 1.0)
        alpha = gaussian_filter(alpha, sigma=1.0, mode="constant")
        return heat, np.clip(alpha, 0.0, 1.0)

    sigma_x = max(float(sigma), float(smooth_factor) * footprint_x)
    sigma_y = max(float(sigma), float(smooth_factor) * footprint_y)
    heat = gaussian_filter(
        heat, sigma=(sigma_y, sigma_x), mode="nearest", truncate=3.5
    )

    # Limit the overlay to tissue represented by extracted patches. A soft
    # distance mask creates a continuous boundary rather than a tiled grid.
    coverage_radius = 1.8 * max(footprint_x, footprint_y)
    coverage = (distance <= coverage_radius).astype(np.float32)
    alpha = gaussian_filter(
        coverage,
        sigma=(max(1.0, 0.45 * footprint_y), max(1.0, 0.45 * footprint_x)),
        mode="constant",
        truncate=3.0,
    )
    alpha = np.clip(alpha, 0.0, 1.0)
    return heat, alpha


def overlay_on_axis(ax, case: dict, prototype: int, args,
                    vmin: float, vmax: float, boxes: Optional[List[int]] = None,
                    base_image: Optional[Image.Image] = None):
    image = (
        base_image.copy() if base_image is not None else
        load_case_thumbnail(case, args, args.max_thumbnail_dim)
    )
    heat, support = make_heatmap(
        case, prototype, image, args.heatmap_sigma,
        args.heatmap_smooth_factor, args.heatmap_style
    )
    ax.imshow(image)
    ax.imshow(
        heat, cmap="turbo", vmin=vmin, vmax=vmax,
        alpha=support * args.heatmap_alpha, interpolation="bilinear",
        rasterized=True,
    )
    if boxes:
        width, height = image.size
        sx = width / float(case["level_dim"][0])
        sy = height / float(case["level_dim"][1])
        colors = plt.get_cmap("tab10")(np.linspace(0, 0.8, len(boxes)))
        for rank, (index, color) in enumerate(zip(boxes, colors), start=1):
            patch_extent = np.asarray(case["patch_extent"], dtype=float)
            x = float(case["coords"][index, 0] + patch_extent[0] / 2.0) * sx
            y = float(case["coords"][index, 1] + patch_extent[1] / 2.0) * sy
            box_width = max(patch_extent[0] * sx * args.box_scale, 3.0)
            box_height = max(patch_extent[1] * sy * args.box_scale, 3.0)
            left = x - box_width / 2.0
            top = y - box_height / 2.0
            # Three concentric strokes preserve the exact patch footprint while
            # remaining visible on both dark tissue and bright heatmap colors.
            for edge_color, line_width, zorder in (
                ("white", 6.5, 20),
                ("black", 4.6, 21),
                (color, 2.8, 22),
            ):
                ax.add_patch(Rectangle(
                    (left, top), box_width, box_height,
                    fill=False, edgecolor=edge_color,
                    linewidth=line_width, zorder=zorder,
                ))
            ax.annotate(
                str(rank),
                xy=(x, y),
                xytext=(0, -16),
                textcoords="offset points",
                color="black",
                fontsize=12,
                fontweight="bold",
                ha="center",
                va="bottom",
                zorder=24,
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    facecolor="white",
                    edgecolor=color,
                    linewidth=2.4,
                    alpha=0.98,
                ),
                arrowprops=dict(
                    arrowstyle="-",
                    color="white",
                    linewidth=2.8,
                    shrinkA=0,
                    shrinkB=2,
                ),
                annotation_clip=False,
            )
    ax.set_axis_off()
    return image


def shared_vmax(cases: Sequence[dict], prototypes: Sequence[int]) -> float:
    positive = []
    for case in cases:
        values = case["assignments"][:, prototypes].reshape(-1)
        values = values[values > 0]
        if values.size:
            positive.append(values)
    if not positive:
        return 1.0
    return max(float(np.percentile(np.concatenate(positive), 99.0)), 1e-4)


def plot_same_prototypes(cases: Sequence[dict], prototypes: Sequence[int], args):
    rows, columns = len(cases), len(prototypes) + 1
    fig, axes = plt.subplots(
        rows, columns, figsize=(2.55 * columns, 2.45 * rows), squeeze=False,
        facecolor="white",
    )
    vmax = shared_vmax(cases, prototypes)
    for row, case in enumerate(cases):
        image = load_case_thumbnail(case, args, args.max_thumbnail_dim)
        axes[row, 0].imshow(image)
        axes[row, 0].set_axis_off()
        axes[row, 0].set_ylabel(
            "\n".join(textwrap.wrap(case["slide_id"].split(".")[0], 22)),
            fontsize=11, labelpad=7,
        )
        for column, prototype in enumerate(prototypes, start=1):
            overlay_on_axis(axes[row, column], case, int(prototype), args, 0, vmax)
            if row == 0:
                axes[row, column].set_title(f"Prototype {prototype + 1:02d}", fontsize=13)
    axes[0, 0].set_title("WSI Thumbnail", fontsize=13)
    color_ax = fig.add_axes([0.38, 0.935, 0.34, 0.016])
    norm = mpl.colors.Normalize(vmin=0, vmax=vmax)
    colorbar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap="turbo"), cax=color_ax,
        orientation="horizontal",
    )
    colorbar.set_label("Sparse Transport Assignment", fontsize=12, labelpad=3)
    colorbar.ax.tick_params(labelsize=9, length=3)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.90, bottom=0.025,
                        wspace=0.025, hspace=0.06)
    stem = args.output_dir / "same_prototypes_across_cases"
    fig.savefig(stem.with_suffix(".png"), dpi=args.dpi, bbox_inches="tight",
                facecolor="white")
    if args.save_pdf:
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return stem


def select_spatially_distinct(coords: np.ndarray, scores: np.ndarray, number: int,
                              min_distance: float, patch_extent: float) -> List[int]:
    order = np.argsort(scores)[::-1]
    selected: List[int] = []
    threshold = min_distance * patch_extent
    for index in order:
        if scores[index] <= 0:
            break
        point = coords[index].astype(float)
        if all(np.linalg.norm(point - coords[previous]) >= threshold for previous in selected):
            selected.append(int(index))
            if len(selected) == number:
                return selected
    for index in order:
        if int(index) not in selected and scores[index] > 0:
            selected.append(int(index))
            if len(selected) == number:
                break
    return selected


@lru_cache(maxsize=4)
def wsi_index(directory: str) -> Dict[str, List[Path]]:
    """Index once, including TCGA UUID subdirectories and mixed-case filenames."""
    index = {}
    for parent, _, files in os.walk(directory):
        for name in files:
            path = Path(parent) / name
            if path.suffix.lower() in {".svs", ".tif", ".tiff", ".ndpi"}:
                index.setdefault(path.stem.casefold(), []).append(path)
    return index


def find_wsi(stem: str, directory: Optional[Path]) -> Optional[Path]:
    if directory is None or not directory.exists():
        return None
    for suffix in (".svs", ".tif", ".tiff", ".ndpi"):
        direct = directory / f"{stem}{suffix}"
        if direct.exists():
            return direct
    matches = wsi_index(str(directory.resolve())).get(stem.casefold(), [])
    if len(matches) > 1:
        raise ValueError(f"Multiple original WSIs match {stem}: {matches}")
    return matches[0] if matches else None


def read_wsi_patch(slide, coord: np.ndarray, patch_extent: np.ndarray,
                   patch_size: int) -> Image.Image:
    """Read the true level-0 footprint, then match the extraction resolution."""
    region = slide.read_region(
        (int(coord[0]), int(coord[1])), 0,
        tuple(int(np.ceil(value)) for value in patch_extent),
    )
    # OpenSlide returns transparent pixels outside the slide. Keep them white.
    image = Image.new("RGB", region.size, "white")
    image.paste(region, mask=region.getchannel("A"))
    if image.size != (patch_size, patch_size):
        image = image.resize((patch_size, patch_size), Image.Resampling.LANCZOS)
    return image


def stitch_context_patch(case: dict, stitch: Image.Image, index: int,
                         output_size: int = 256) -> Image.Image:
    sx = stitch.width / float(case["level_dim"][0])
    sy = stitch.height / float(case["level_dim"][1])
    patch_extent = np.asarray(case["patch_extent"], dtype=float)
    center_x = (case["coords"][index, 0] + patch_extent[0] / 2.0) * sx
    center_y = (case["coords"][index, 1] + patch_extent[1] / 2.0) * sy
    radius = max(28, int(max(patch_extent[0] * sx, patch_extent[1] * sy) * 6))
    box = (
        max(0, int(center_x - radius)), max(0, int(center_y - radius)),
        min(stitch.width, int(center_x + radius)),
        min(stitch.height, int(center_y + radius)),
    )
    return stitch.crop(box).resize((output_size, output_size), getattr(Image, "Resampling", Image).LANCZOS)


@torch.inference_mode()
def compute_pathway_drivers(model, case: dict, pathway_names: Sequence[str],
                            args, device: torch.device,
                            pathway_mask: Optional[np.ndarray] = None) -> np.ndarray:
    features = load_slide_features(case["slide_id"], args).to(device)
    molecular = torch.as_tensor(case["pathway"], device=device)
    _, base_aux = model(features, molecular, return_aux=True, compute_intervention=False)
    base_assignment = base_aux["transport_plan"] * float(len(features))
    sensitivity = torch.zeros(
        len(pathway_names), base_assignment.shape[1], device="cpu"
    )
    mask_t = None
    if pathway_mask is not None:
        mask_t = torch.as_tensor(pathway_mask, device=device) > 0
    elif hasattr(model, "pathway_mask"):
        mask_t = model.pathway_mask > 0
    for pathway_index in range(len(pathway_names)):
        altered = molecular.clone()
        if mask_t is not None and altered.numel() == mask_t.shape[1]:
            altered[mask_t[pathway_index]] = 0.0
        else:
            altered[pathway_index] = 0.0
        _, altered_aux = model(features, altered, return_aux=True, compute_intervention=False)
        altered_assignment = altered_aux["transport_plan"] * float(len(features))
        sensitivity[pathway_index] = (
            altered_assignment - base_assignment
        ).abs().mean(dim=0).detach().cpu()
        del altered_aux, altered_assignment
    del features, molecular, base_aux, base_assignment
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return sensitivity.numpy()


def pathway_short_name(name: str, width: int = 28) -> str:
    value = str(name).replace("KEGG_", "").replace("_", " ").title()
    return "\n".join(textwrap.wrap(value, width=width)[:2])


def save_prototype_evidence(case: dict, prototypes: Sequence[int], pathway_names,
                            sensitivity: Optional[np.ndarray], args):
    """Save every prototype heatmap and its top patches as separate files."""
    vmax = shared_vmax([case], prototypes)
    wsi_path = find_wsi(case["slide_id"], args.wsi_dir)
    if wsi_path is None:
        raise FileNotFoundError(f"Original WSI required for {case['slide_id']} under {args.wsi_dir}")
    import openslide
    wsi_slide = openslide.OpenSlide(str(wsi_path))
    try:
        if tuple(wsi_slide.dimensions) != tuple(int(value) for value in case["level_dim"]):
            raise ValueError(f"Original WSI dimensions {wsi_slide.dimensions} differ from HDF5 "
                             f"geometry {tuple(case['level_dim'])} for {case['slide_id']}")
        base_thumbnail = wsi_slide.get_thumbnail(
            (args.max_thumbnail_dim, args.max_thumbnail_dim)
        ).convert("RGB")
    except Exception:
        wsi_slide.close()
        raise

    top_rows = []
    output_files = []
    patch_source = "original_wsi"

    try:
        for prototype in prototypes:
            prototype = int(prototype)
            prototype_dir = args.output_dir / f"prototype_{prototype + 1:02d}"
            prototype_dir.mkdir(parents=True, exist_ok=True)
            selected = select_spatially_distinct(
                case["coords"],
                case["assignments"][:, prototype],
                args.top_patches,
                args.min_patch_distance,
                float(np.max(case["patch_extent"])),
            )

            # Save only the WSI heatmap canvas: no title, colorbar, axes, or
            # surrounding whitespace. Match the figure aspect and pixel size
            # to the thumbnail so the exported PNG contains just the image.
            heatmap_base = base_thumbnail.copy()
            image_width, image_height = heatmap_base.size
            fig = plt.figure(
                figsize=(image_width / args.dpi, image_height / args.dpi),
                dpi=args.dpi,
                frameon=False,
            )
            ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
            overlay_on_axis(
                ax, case, prototype, args, 0.0, vmax, boxes=selected,
                base_image=heatmap_base,
            )
            heatmap_path = prototype_dir / "transport_heatmap.png"
            fig.savefig(
                heatmap_path, dpi=args.dpi, bbox_inches=None,
                pad_inches=0, facecolor="white"
            )
            output_files.append(str(heatmap_path))
            heatmap_svg = prototype_dir / "transport_heatmap.svg"
            fig.savefig(
                heatmap_svg, bbox_inches=None, pad_inches=0, facecolor="white"
            )
            output_files.append(str(heatmap_svg))
            if args.save_pdf:
                heatmap_pdf = prototype_dir / "transport_heatmap.pdf"
                fig.savefig(
                    heatmap_pdf, bbox_inches=None, pad_inches=0,
                    facecolor="white"
                )
                output_files.append(str(heatmap_pdf))
            plt.close(fig)

            prototype_rows = []
            for rank, index in enumerate(selected, start=1):
                patch = read_wsi_patch(wsi_slide, case["coords"][index],
                                       case["patch_extent"], int(case["patch_size"]))
                source = "original_wsi"

                q_value = float(case["assignments"][index, prototype])
                patch_name = f"rank_{rank:02d}_q_{q_value:.3f}.png"
                patch_path = prototype_dir / patch_name
                patch.save(patch_path)
                output_files.append(str(patch_path))
                row = {
                    "slide_id": case["slide_id"],
                    "prototype": prototype + 1,
                    "rank": rank,
                    "patch_index": int(index),
                    "coord_x": int(case["coords"][index, 0]),
                    "coord_y": int(case["coords"][index, 1]),
                    "transport_assignment": q_value,
                    "patch_source": source,
                    "raw_wsi": str(wsi_path),
                    "read_level": 0,
                    "read_width_level0": int(np.ceil(case["patch_extent"][0])),
                    "read_height_level0": int(np.ceil(case["patch_extent"][1])),
                    "output_patch_size": int(case["patch_size"]),
                    "patch_file": str(patch_path),
                }
                prototype_rows.append(row)
                top_rows.append(row)

            write_csv(
                prototype_dir / "top_patch_assignments.csv", prototype_rows
            )

            pathway_drivers = []
            if sensitivity is not None:
                order = np.argsort(sensitivity[:, prototype])[::-1][:10]
                pathway_drivers = [
                    {
                        "rank": rank,
                        "pathway": pathway_names[int(pathway_index)],
                        "mean_absolute_transport_change": float(
                            sensitivity[int(pathway_index), prototype]
                        ),
                    }
                    for rank, pathway_index in enumerate(order, start=1)
                ]
                write_csv(
                    prototype_dir / "pathway_driver_sensitivity.csv",
                    pathway_drivers,
                )

            prototype_metadata = {
                "slide_id": case["slide_id"],
                "patient_id": case["patient_id"],
                "prototype": prototype + 1,
                "mass": float(case["mass"][prototype]),
                "pathway_prior": float(case["prior"][prototype]),
                "risk_attention_weight": float(case["weight"][prototype]),
                "prototype_deletion_effect": float(
                    case["causal_effect"][prototype]
                ),
                "active": bool(case["mass"][prototype] > 1e-8),
                "heatmap": str(heatmap_path),
                "top_patches": prototype_rows,
                "pathway_drivers": pathway_drivers,
                "interpretation": (
                    "q is the row-normalized sparse patch-to-prototype "
                    "transport assignment; it is not a risk score."
                ),
            }
            with (prototype_dir / "prototype_metadata.json").open(
                "w", encoding="utf-8"
            ) as handle:
                json.dump(
                    prototype_metadata, handle, indent=2, ensure_ascii=False
                )
    finally:
        if wsi_slide is not None:
            wsi_slide.close()

    return top_rows, patch_source, output_files


def write_csv(path: Path, rows: Sequence[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = get_args()
    configure_style()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    base_output_dir = Path(args.output_dir)
    batch_root = base_output_dir / f"fold_{args.fold}_{args.split}_slides"
    batch_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_args = prepare_train_args(args)
    (
        train_records,
        val_records,
        test_records,
        scores,
        pathway_mask,
        pathway_names,
        genes,
        gene_mean,
        gene_std,
    ) = load_fold_context(args, train_args)
    model = load_model(args, train_args, len(pathway_names), device, pathway_mask=pathway_mask)

    split_map = {
        "train": train_records,
        "val": val_records,
        "test": test_records,
        "all": train_records + val_records + test_records,
    }
    records = []
    seen = set()
    for record in split_map[args.split]:
        slide_id = str(record["slide_id"])
        if slide_id not in seen:
            records.append(record)
            seen.add(slide_id)

    available = valid_records(records, args)
    if args.slide_id:
        query = str(args.slide_id).lower()
        matches = [
            record for record in available
            if str(record["slide_id"]).lower() == query
            or str(record["slide_id"]).lower().startswith(query)
        ]
        if len(matches) > 1:
            raise ValueError(
                f"--slide-id '{args.slide_id}' matched {len(matches)} slides; "
                "provide the complete slide ID"
            )
        available = matches
    if args.limit > 0:
        available = available[: args.limit]
    if not available:
        raise ValueError(
            f"No aligned {args.split} slides have feature (.h5/.pt), coordinate HDF5, "
            "and original WSI files. Check --feat-dir, --h5-dir and --wsi-dir."
        )

    print(
        f"Individual export: {len(available)} slide(s), split={args.split}, "
        f"fold={args.fold}"
    )
    print(f"Patch source: original WSI only, recursively matched under {args.wsi_dir}")
    if not args.with_pathway_drivers:
        print("Per-slide pathway occlusion: disabled (use --with-pathway-drivers to enable)")
    if not args.save_pdf:
        print("PDF export: disabled (use --save-pdf to enable)")

    manifest_rows = []
    manifest_path = batch_root / "all_slides_manifest.csv"
    start_time = time.perf_counter()

    for position, record in enumerate(available, start=1):
        slide_id = str(record["slide_id"])
        patient_id = str(record.get("patient_id", data._patient_id(slide_id)))
        slide_dir = batch_root / slide_id
        metadata_path = slide_dir / "visualization_metadata.json"
        manifest_row = {
            "index": position,
            "total": len(available),
            "slide_id": slide_id,
            "patient_id": patient_id,
            "status": "",
            "risk": "",
            "num_patches": "",
            "active_prototypes": "",
            "output_dir": str(slide_dir),
            "error": "",
        }

        if metadata_path.exists() and not args.overwrite:
            existing = json.loads(metadata_path.read_text(encoding="utf-8"))
            if existing.get("patch_source") == "original_wsi":
                manifest_row["status"] = "skipped_existing"
                manifest_rows.append(manifest_row)
                write_csv(manifest_path, manifest_rows)
                print(f"[{position}/{len(available)}] Skip existing original-WSI export: {slide_id}")
                continue
            print(f"[{position}/{len(available)}] Replacing old thumbnail-context export: {slide_id}")

        slide_dir.mkdir(parents=True, exist_ok=True)
        original_output_dir = args.output_dir
        args.output_dir = slide_dir
        case = None
        try:
            print(f"[{position}/{len(available)}] Inference: {slide_id}")
            pathway = pathway_for_record(record, scores)
            case = infer_record(model, record, pathway, args, device)
            if args.prototype > 0:
                if args.prototype > len(case["mass"]):
                    raise ValueError(
                        f"Prototype {args.prototype} is outside 1..{len(case['mass'])}"
                    )
                prototypes = np.asarray([args.prototype - 1], dtype=int)
            else:
                prototypes = choose_reference_prototypes(case, args.num_prototypes)

            sensitivity = None
            if args.with_pathway_drivers:
                print(f"  Computing {len(pathway_names)} pathway occlusions...")
                sensitivity = compute_pathway_drivers(
                    model, case, pathway_names, args, device, pathway_mask=pathway_mask
                )

            top_patch_rows, patch_source, output_files = save_prototype_evidence(
                case, prototypes, pathway_names, sensitivity, args
            )

            if args.save_overview:
                overview_stem = plot_same_prototypes([case], prototypes, args)
                output_files.append(str(overview_stem.with_suffix(".png")))
                if args.save_pdf:
                    output_files.append(str(overview_stem.with_suffix(".pdf")))

            activation_rows = []
            for prototype in range(len(case["mass"])):
                activation_rows.append({
                    "fold": args.fold,
                    "split": args.split,
                    "slide_id": slide_id,
                    "patient_id": case["patient_id"],
                    "risk": case["risk"],
                    "num_patches": case["num_patches"],
                    "prototype": prototype + 1,
                    "mass": float(case["mass"][prototype]),
                    "pathway_prior": float(case["prior"][prototype]),
                    "risk_attention_weight": float(case["weight"][prototype]),
                    "prototype_deletion_effect": float(case["causal_effect"][prototype]),
                    "active": int(case["mass"][prototype] > 1e-8),
                    "displayed": int(prototype in set(map(int, prototypes))),
                })
            write_csv(slide_dir / "prototype_activation_summary.csv", activation_rows)
            write_csv(slide_dir / "top_patch_assignments.csv", top_patch_rows)

            driver_rows = []
            if sensitivity is not None:
                for prototype in prototypes:
                    order = np.argsort(sensitivity[:, prototype])[::-1][:10]
                    for rank, pathway_index in enumerate(order, start=1):
                        driver_rows.append({
                            "slide_id": slide_id,
                            "prototype": int(prototype) + 1,
                            "rank": rank,
                            "pathway": pathway_names[int(pathway_index)],
                            "mean_absolute_transport_change": float(
                                sensitivity[int(pathway_index), int(prototype)]
                            ),
                            "ablation_value": 0.0,
                            "ablation_interpretation": (
                                "training-mean standardized pathway activity"
                            ),
                        })
                write_csv(slide_dir / "pathway_driver_sensitivity.csv", driver_rows)

            wsi_path = find_wsi(slide_id, args.wsi_dir)
            metadata = {
                "method": "PSCT-MIL per-slide sparse transport visualization",
                "fold": args.fold,
                "split": args.split,
                "checkpoint": str(
                    args.checkpoint_dir / f"psct_mil_fold_{args.fold}.pth"
                ),
                "slide_id": slide_id,
                "patient_id": case["patient_id"],
                "risk": case["risk"],
                "num_patches": case["num_patches"],
                "displayed_prototypes_one_based": (prototypes + 1).tolist(),
                "active_prototypes_one_based": (
                    np.flatnonzero(case["mass"] > 1e-8) + 1
                ).tolist(),
                "patch_source": patch_source,
                "raw_wsi": str(wsi_path) if wsi_path is not None else None,
                "patch_size_pixels_at_extraction_level": case["patch_size"],
                "feature_dim": train_args.input_dim,
                "pathway_normalization": "saved_training_mean_std",
                "patch_level": case["patch_level"],
                "patch_extent_level0": np.asarray(
                    case["patch_extent"], dtype=float
                ).tolist(),
                "level0_dimensions": np.asarray(
                    case["level_dim"], dtype=int
                ).tolist(),
                "coordinate_space": "level-0",
                "pathway_driver_definition": (
                    "Mean absolute change in patch-to-prototype assignment after "
                    "setting one standardized pathway activity to zero (training mean)."
                    if sensitivity is not None else "disabled"
                ),
                "interpretation_scope": (
                    "Heatmaps show pathway-conditioned prototype transport "
                    "assignments, not measured spatial pathway expression."
                ),
                "num_pathways": len(pathway_names),
                "num_common_genes": len(genes),
                "outputs": output_files,
            }
            with metadata_path.open("w", encoding="utf-8") as handle:
                json.dump(metadata, handle, indent=2, ensure_ascii=False)

            manifest_row.update({
                "status": "completed",
                "risk": case["risk"],
                "num_patches": case["num_patches"],
                "active_prototypes": int(np.sum(case["mass"] > 1e-8)),
            })
        except Exception as error:
            manifest_row["status"] = "failed"
            manifest_row["error"] = f"{type(error).__name__}: {error}"
            print(f"  FAILED: {manifest_row['error']}")
        finally:
            args.output_dir = original_output_dir
            manifest_rows.append(manifest_row)
            write_csv(manifest_path, manifest_rows)
            del case
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        elapsed = time.perf_counter() - start_time
        average = elapsed / position
        remaining = average * (len(available) - position)
        print(
            f"  Status={manifest_row['status']} | elapsed={elapsed / 60:.1f} min "
            f"| ETA={remaining / 60:.1f} min"
        )

    completed = sum(row["status"] == "completed" for row in manifest_rows)
    skipped = sum(row["status"] == "skipped_existing" for row in manifest_rows)
    failed = sum(row["status"] == "failed" for row in manifest_rows)
    print(
        f"Finished: completed={completed}, skipped={skipped}, failed={failed}\n"
        f"Outputs: {batch_root}\nManifest: {manifest_path}"
    )


if __name__ == "__main__":
    main()
