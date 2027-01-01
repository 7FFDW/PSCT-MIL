"""Synthetic PSCT-MIL tests for training, output protection and visualization."""
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "psct_mil"))

from psct_mil import PSCTMILSurvival, psct_mil_loss
from train import prepare_output_dir, save_checkpoint
import visualize_psct_transport as vis


def test_psct_mil_forward_backward_and_intervention():
    torch.manual_seed(42)
    num_pathways, num_genes, input_dim = 186, 512, 1536
    rng = np.random.default_rng(42)
    mask = np.zeros((num_pathways, num_genes), dtype=np.float32)
    for p in range(num_pathways):
        cols = rng.choice(num_genes, size=12, replace=False)
        mask[p, cols] = 1.0

    model = PSCTMILSurvival(
        input_dim=input_dim,
        pathway_dim=num_pathways,
        pathway_mask=mask,
        hidden_dim=128,
        pathway_hidden_dim=128,
        num_prototypes=16,
        transport_iters=6,
    )

    batch_size, n_patches = 8, 64
    x_b = torch.randn(batch_size, n_patches, input_dim)
    g_b = torch.randn(batch_size, num_genes)
    t_b = torch.linspace(100.0, 2000.0, batch_size)
    e_b = torch.tensor([1, 0, 1, 1, 0, 1, 0, 1], dtype=torch.float32)

    risk_b, aux_b = model.forward_batched(x_b, g_b, return_aux=True)
    loss, _ = psct_mil_loss(risk_b, t_b, e_b, aux_b)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()

    model.eval()
    with torch.no_grad():
        x_s = torch.randn(120, input_dim)
        g_s = torch.randn(num_genes)
        risk_s, aux_s = model(x_s, g_s, return_aux=True, compute_intervention=True)
        assert torch.isfinite(risk_s), "Non-finite risk score"
        prior = aux_s["pathway_prior"]
        mass = aux_s["prototype_mass"]
        plan = aux_s["transport_plan"]
        ceff = aux_s["causal_effect"]
        assert abs(float(prior.sum().item()) - 1.0) < 1e-4
        assert abs(float(mass.sum().item()) - 1.0) < 1e-4
        assert (prior == 0).any() or (plan == 0).any(), "Expected exact zeros from sparsemax"
        assert ceff.shape == (16,) and torch.isfinite(ceff).all()

    print(
        f"[1/3] Model smoke PASSED | loss={float(loss.detach()):.4f} | "
        f"active_prior={(prior > 0).sum().item()}/16 | "
        f"active_mass={(mass > 0).sum().item()}/16 | "
        f"max_|delta_r|={float(ceff.abs().max()):.4f}"
    )


def test_output_protection():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "runs" / "BRCA"
        assert Path(prepare_output_dir(base, resume=False)) == base
        checkpoint = base / "best.pth"
        save_checkpoint({"weight": torch.tensor([1.0])}, checkpoint)
        original = checkpoint.read_bytes()

        def fail_write(state, path):
            Path(path).write_bytes(b"partial")
            raise OSError("Simulated write failure")

        with patch("torch.save", side_effect=fail_write):
            try:
                save_checkpoint({"weight": torch.tensor([2.0])}, checkpoint)
            except OSError as exc:
                assert "Simulated write failure" in str(exc)
            else:
                raise AssertionError("Expected the write to fail")
        assert checkpoint.read_bytes() == original
        assert list(base.iterdir()) == [checkpoint]

        with ThreadPoolExecutor(max_workers=3) as pool:
            runs = list(pool.map(lambda _: Path(prepare_output_dir(base, resume=False)), range(3)))
        assert set(runs) == {base / f"run_{n:03d}" for n in (1, 2, 3)}
        assert Path(prepare_output_dir(runs[0], resume=True)) == runs[0]
        assert checkpoint.read_bytes() == original

    print("[2/3] Concurrent launches and interrupted checkpoint write PASSED!")


def test_train_fresh_default_and_visualization_roundtrip():
    """Verify: (a) train.py trains fresh by default (does not reuse stale checkpoint),
    (b) visualize_psct_transport loads saved gene_mean/gene_std/pathway_mask/config cleanly,
    (c) infer_record and compute_pathway_drivers run without error."""
    rng = np.random.default_rng(7)
    n_patients, n_genes, n_pathways, feat_dim = 18, 40, 6, 32

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        feat_dir = tmp / "feats"
        split_dir = tmp / "splits"
        out_dir = tmp / "out"
        feat_dir.mkdir()
        split_dir.mkdir()

        pids = [f"TCGA-01-{i:04d}" for i in range(n_patients)]
        sids = [f"{pid}-01Z-00-DX1" for pid in pids]

        # Write synthetic HDF5 slide features + coordinates
        for sid in sids:
            with h5py.File(feat_dir / f"{sid}.h5", "w") as h5f:
                h5f.create_dataset("features", data=rng.normal(size=(24, feat_dim)).astype(np.float32))
                coords = np.stack([np.arange(24) * 256, np.zeros(24, dtype=np.int64)], axis=1)
                ds = h5f.create_dataset("coords", data=coords)
                ds.attrs["patch_size"] = 256
                ds.attrs["level0_width"] = 8192
                ds.attrs["level0_height"] = 4096

        # Clinical CSV (using standard censorship column)
        clin = pd.DataFrame({
            "slide_id": sids,
            "case_id": pids,
            "survival_days": np.linspace(120, 1800, n_patients),
            "censorship": [0 if i % 2 == 0 else 1 for i in range(n_patients)],
        })
        clin_csv = tmp / "clinical.csv"
        clin.to_csv(clin_csv, index=False)

        # Split CSV (patient-disjoint: 10 train, 4 val, 4 test)
        split_df = pd.DataFrame({
            "train": pd.Series(sids[:10]),
            "val": pd.Series(sids[10:14]),
            "test": pd.Series(sids[14:18]),
        })
        split_df.to_csv(split_dir / "fold_1.csv", index=False)

        # Gene expression (genes x samples) + KEGG binary pathway map (pathways x genes)
        gene_names = [f"GENE_{g:03d}" for g in range(n_genes)]
        expr = pd.DataFrame(rng.normal(size=(n_genes, n_patients)), index=gene_names, columns=[f"{p}-01A" for p in pids])
        gene_csv = tmp / "gene.csv"
        expr.to_csv(gene_csv)

        pw_names = [f"KEGG_PW_{p:02d}" for p in range(n_pathways)]
        pmask = np.zeros((n_pathways, n_genes), dtype=int)
        for p_i in range(n_pathways):
            pmask[p_i, rng.choice(n_genes, size=8, replace=False)] = 1
        pw_csv = tmp / "kegg_map.csv"
        pd.DataFrame(pmask, index=pw_names, columns=gene_names).to_csv(pw_csv)

        base_cmd = [
            sys.executable, "-B", str(ROOT / "psct_mil" / "train.py"),
            "--feat-dir", str(feat_dir),
            "--csv-dir", str(split_dir),
            "--survival-csv", str(clin_csv),
            "--gene-expression", str(gene_csv),
            "--pathway-map", str(pw_csv),
            "--output-dir", str(out_dir),
            "--fold-list", "1",
            "--strict-patient-split",
            "--input-dim", str(feat_dim),
            "--hidden-dim", "16",
            "--pathway-hidden-dim", "16",
            "--adapter-rank", "8",
            "--batch-size", "6",
            "--n-event-per-batch", "2",
            "--max-instances", "16",
            "--val-fast-instances", "0",
            "--epochs", "2",
            "--min-epoch-select", "1",
            "--no-plot-km",
        ]

        # Run 1 with K=6
        r1 = subprocess.run(base_cmd + ["--num-prototypes", "6"], capture_output=True, text=True)
        assert r1.returncode == 0, f"train.py Run 1 failed:\n{r1.stdout}\n{r1.stderr}"
        cfg1 = json.loads((out_dir / "psct_mil_fold_1_config.json").read_text(encoding="utf-8"))
        assert cfg1["num_prototypes"] == 6

        original = {p.name: p.read_bytes() for p in out_dir.iterdir() if p.is_file()}
        assert {"psct_mil_fold_1.pth", "psct_mil_fold_1_pathway_meta.npz",
                "psct_mil_fold_1_config.json", "results.json", "psct_mil_test_results.xlsx"} <= original.keys()

        # A different K must train from scratch and leave all original files intact.
        r2 = subprocess.run(base_cmd + ["--num-prototypes", "8"], capture_output=True, text=True)
        assert r2.returncode == 0, f"train.py Run 2 (fresh, isolated) failed:\n{r2.stdout}\n{r2.stderr}"
        new_dir = out_dir / "run_001"
        assert f"Output directory: {new_dir.resolve()}" in r2.stdout
        assert {p.name: p.read_bytes() for p in out_dir.iterdir() if p.is_file()} == original
        cfg2 = json.loads((new_dir / "psct_mil_fold_1_config.json").read_text(encoding="utf-8"))
        assert cfg2["num_prototypes"] == 8

        # Explicit resume must keep the selected run's model and use that same folder.
        checkpoint = new_dir / "psct_mil_fold_1.pth"
        saved = checkpoint.read_bytes()
        resume_cmd = base_cmd.copy()
        resume_cmd[resume_cmd.index("--output-dir") + 1] = str(new_dir)
        resumed = subprocess.run(resume_cmd + ["--resume"], capture_output=True, text=True)
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        assert "Using existing checkpoint:" in resumed.stdout
        assert checkpoint.read_bytes() == saved and not (new_dir / "run_001").exists()

        # Visualization checkpoint loading + inference + pathway occlusion roundtrip
        vargs = SimpleNamespace(
            fold=1,
            feat_dir=feat_dir,
            h5_dir=feat_dir,
            csv_dir=split_dir,
            survival_csv=clin_csv,
            gene_expression=gene_csv,
            pathway_map=pw_csv,
            checkpoint_dir=new_dir,
            patch_size=0,
        )
        targs = vis.prepare_train_args(vargs)
        _, _, test_recs, expr_z, p_mask, p_names, _, _, _ = vis.load_fold_context(vargs, targs)
        device = torch.device("cpu")
        model = vis.load_model(vargs, targs, len(p_names), device, pathway_mask=p_mask)
        assert model.num_prototypes == 8
        rec = test_recs[0]
        mol = vis.pathway_for_record(rec, expr_z)
        case = vis.infer_record(model, rec, mol, vargs, device)
        assert case["causal_effect"].shape == (8,) and np.isfinite(case["causal_effect"]).all()
        sens = vis.compute_pathway_drivers(model, case, p_names, vargs, device, pathway_mask=p_mask)
        assert sens.shape == (n_pathways, 8) and np.isfinite(sens).all()

    print("[3/3] Fresh training, resume and visualization roundtrip PASSED!")


if __name__ == "__main__":
    test_psct_mil_forward_backward_and_intervention()
    test_output_protection()
    test_train_fresh_default_and_visualization_roundtrip()
