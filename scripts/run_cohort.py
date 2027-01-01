"""Run five-fold PSCT-MIL training or full paper ablation experiments for a TCGA cohort."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser(description="PSCT-MIL cohort launcher")
    p.add_argument("--cohort", required=True, choices=["BLCA", "BRCA", "LUAD", "UCEC", "GBMLGG"])
    p.add_argument("--mode", choices=["train", "ablations"], default="train")
    p.add_argument("--data-root", default="data", help="Root directory containing TCGA features, splits, clinical, and gene CSVs")
    p.add_argument("--output-root", default="runs")
    p.add_argument("--output-dir", help="Override the cohort path. Fresh runs get a subdirectory if the path exists.")
    p.add_argument("--resume", action="store_true", help="Reuse the specified run and update its reports")
    p.add_argument("--device-ids", default="0")
    p.add_argument("--seed", type=int, default=42)
    args, extra = p.parse_known_args()

    cfg = json.loads((ROOT / "configs" / "cohorts.json").read_text(encoding="utf-8"))[args.cohort]
    dr = Path(args.data_root)
    out_dir = Path(args.output_root) / args.cohort
    if args.mode == "ablations":
        out_dir = out_dir / "paper_experiments"
    if args.output_dir:
        out_dir = Path(args.output_dir)

    common = [
        "--feat-dir", str(dr / "TCGA" / args.cohort / "uni2_h"),
        "--csv-dir", str(dr / "splits" / args.cohort),
        "--survival-csv", str(dr / "clinical" / f"{args.cohort}.csv"),
        "--gene-expression", str(dr / "gene" / f"{args.cohort}.csv"),
        "--pathway-map", str(dr / "gene" / "kegg_pathway_gene_map.csv"),
        "--device-ids", args.device_ids,
        "--seed", str(args.seed),
        "--output-dir", str(out_dir),
    ]
    if args.resume:
        common.append("--resume")

    if args.mode == "train":
        cmd = [
            sys.executable, str(ROOT / "psct_mil" / "train.py"),
            *common,
            "--fold-list", "1", "2", "3", "4", "5",
            "--strict-patient-split",
            "--km-risk-cutoff", "train_median",
            "--auc-times", "365", "1095", "1825",
            *cfg["cli_args"],
            *extra,
        ]
    else:
        cmd = [
            sys.executable, str(ROOT / "psct_mil" / "run_paper_experiments.py"),
            "--cohort", args.cohort,
            *common,
            *cfg["cli_args"],
            *extra,
        ]

    print("Executing:", " ".join(cmd), flush=True)
    # Forward the selected run path and progress when the launcher is redirected on Windows.
    raise SystemExit(subprocess.call(cmd, stdout=sys.stdout, stderr=sys.stderr))


if __name__ == "__main__":
    main()
