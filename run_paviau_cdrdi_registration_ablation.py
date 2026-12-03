"""PaviaU CDRDI: explicit registration vs deformation-aware fusion ablation.

2x2 paired design:
  estimated geometry x explicit LR-HSI registration
  oracle geometry    x explicit LR-HSI registration
  estimated geometry x deformation-aware physical diffusion
  oracle geometry    x deformation-aware physical diffusion

The explicit-registration arm inverse-resamples the observed LR-HSI using the
estimated/oracle HR geometry converted to the LR grid, then uses the registered
Raw-MSI Direct checkpoint. The deformation-aware arm keeps the LR observation
unaltered and embeds the geometry in the progressive physical acquisition
operator, using the Stage-2D estimated-geometry-adapted diffusion checkpoint.

All conditions share each synthetic observation, HR-MSI, GT, case schedule,
output mode and common valid evaluation mask. HPGC/GIGI is disabled.
An optional independently trained explicit-adapted checkpoint adds two arms
that isolate the acquisition strategy after matching the Stage-2D budget.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

import train_innovation3_gigi as registered_pipeline
import train_innovation3_gigi_cdrdi as pipeline
from cdrdi_geometry import sample_synthetic_geometry
from utils import set_seed
from explicit_lr_registration import inverse_register_lr
from tablex_protocol import validate_adapted_record


METRICS = ("PSNR", "SAM", "SSIM", "ERGAS", "CC", "RMSE")
VARIANTS = (
    "Estimated + Explicit Registration",
    "Oracle + Explicit Registration",
    "Estimated + Deformation-aware",
    "Oracle + Deformation-aware",
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="PaviaU CDRDI estimated/oracle x registration/deformation-aware ablation"
    )
    p.add_argument("--dataset", choices=("PaviaU",), default="PaviaU")
    p.add_argument("--data_root", default="./data/raw")
    p.add_argument("--geometry_checkpoint",
                   default="./checkpoints/cdrdi_stage1/PaviaU_recursive_k6_finalonly_300ep_lr1e4.pth")
    p.add_argument("--diffusion_checkpoint",
                   default="./checkpoints/PaviaU/PaviaU_estimated_deform_diffusion_k9_stage2d_A.pth")
    p.add_argument("--registered_checkpoint",
                   default="./checkpoints/PaviaU/PaviaU_innovation1_physical_raw_direct.pth")
    p.add_argument("--registered_full_checkpoint",
                   default="./checkpoints/PaviaU/PaviaU_innovation3_gigi_full.pth",
                   help="Registered Full HPGC checkpoint used only to recover the exact registered-baseline loading/config metadata.")
    p.add_argument("--output_dir",
                   default="./results/ablation_cdrdi_registration/PaviaU")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--cases", type=int, default=10)
    p.add_argument("--max_samples", type=int, default=0,
                   help="0 evaluates the complete test split; positive values are smoke tests.")
    p.add_argument("--geometry_steps", type=int, default=9)

    p.add_argument("--patch_size", type=int, default=64)
    p.add_argument("--stride", type=int, default=32)
    p.add_argument("--test_size", type=int, default=128)
    p.add_argument("--scale_ratio", type=int, default=4)
    p.add_argument("--srf_interp", choices=("pchip", "linear"), default="pchip")
    p.add_argument("--diffusion_steps", type=int, default=12)
    p.add_argument("--mtf_nyquist", type=float, default=0.2)
    p.add_argument("--psf_truncate", type=float, default=3.0)

    p.add_argument("--geometry_base_channels", type=int, default=32)
    p.add_argument("--max_translation", type=float, default=4.0)
    p.add_argument("--max_rotation_deg", type=float, default=2.0)
    p.add_argument("--max_local_px", type=float, default=4.0)
    p.add_argument("--control_grid", type=int, default=5)
    p.add_argument("--min_jacobian", type=float, default=0.5)

    p.add_argument("--diffusion_base_channels", type=int, default=64)
    p.add_argument("--time_dim", type=int, default=256)
    p.add_argument("--spectral_hidden", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=0)

    p.add_argument("--inverse_iterations", type=int, default=40)
    p.add_argument("--inverse_tolerance", type=float, default=1e-4)
    p.add_argument("--inverse_valid_margin_lr", type=int, default=3)
    p.add_argument("--inverse_residual_tolerance", type=float, default=0.10)
    p.add_argument("--overwrite_output", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--explicit_adapted_checkpoint", default="",
                   help="Separately trained explicit-registration predictor; adds both Adapted arms.")
    p.add_argument("--diffusion_output", choices=("state", "terminal_correction"), default="state")
    return p.parse_args(argv)


def _read_record(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_sha256(value: torch.Tensor) -> str:
    value = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return hashlib.sha256(
        str(tuple(value.shape)).encode("utf-8") + value.numpy().tobytes()
    ).hexdigest()


def _validate_checkpoints(args):
    paths = {
        "geometry": Path(args.geometry_checkpoint),
        "estimated_diffusion": Path(args.diffusion_checkpoint),
        "registered_diffusion": Path(args.registered_checkpoint),
        "registered_full_metadata": Path(args.registered_full_checkpoint),
    }
    for label, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{label} checkpoint missing: {path}")

    geo = _read_record(paths["geometry"])
    est_d2 = _read_record(paths["estimated_diffusion"])
    reg_d2 = _read_record(paths["registered_diffusion"])
    reg_full = _read_record(paths["registered_full_metadata"])
    if not all(isinstance(x, dict) for x in (geo, est_d2, reg_d2, reg_full)):
        raise TypeError("Expected PyTorch checkpoint dictionaries")

    gx = geo.get("extra", {}) or {}
    dx = est_d2.get("extra", {}) or {}
    rx = reg_full.get("extra", {}) or {}
    if not all(isinstance(x, dict) for x in (gx, dx, rx)):
        raise TypeError("Checkpoint extra metadata must be dictionaries")

    if gx.get("dataset") not in (None, "PaviaU"):
        raise ValueError("CDRDI checkpoint is not a PaviaU checkpoint")
    if gx.get("variant") not in (None, "recursive"):
        raise ValueError("Expected the trained recursive CDRDI checkpoint")
    if gx.get("steps") not in (None, 6):
        raise ValueError(f"Expected K=6-trained CDRDI weights, got {gx.get('steps')}")

    if dx.get("dataset") not in (None, "PaviaU"):
        raise ValueError("Estimated Stage-2D checkpoint is not PaviaU")
    expected_d2 = {
        "geometry_steps": args.geometry_steps,
        "diffusion_steps": args.diffusion_steps,
        "base_channels": args.diffusion_base_channels,
        "time_dim": args.time_dim,
        "spectral_hidden": args.spectral_hidden,
    }
    for key, expected in expected_d2.items():
        actual = dx.get(key)
        if actual is not None and int(actual) != int(expected):
            raise ValueError(
                f"Estimated Stage-2D metadata mismatch: {key}={actual}, expected {expected}"
            )
    trained_geometry_path = dx.get("geometry_checkpoint")
    if trained_geometry_path:
        if Path(str(trained_geometry_path)).name != paths["geometry"].name:
            raise ValueError(
                "The supplied CDRDI checkpoint differs from the geometry checkpoint "
                "recorded by Stage-2D: "
                f"{Path(str(trained_geometry_path)).name} vs {paths['geometry'].name}"
            )

    if rx.get("dataset") not in (None, "PaviaU"):
        raise ValueError("Registered Full HPGC metadata checkpoint is not PaviaU")
    if rx.get("variant") not in (None, "full"):
        raise ValueError("registered_full_checkpoint must be the registered Full HPGC checkpoint")
    recorded_baseline = rx.get("baseline_checkpoint")
    if recorded_baseline and Path(str(recorded_baseline)).name != paths["registered_diffusion"].name:
        raise ValueError(
            "Registered baseline path does not match the baseline used by registered Full HPGC: "
            f"{Path(str(recorded_baseline)).name} vs {paths['registered_diffusion'].name}"
        )

    baseline_type = rx.get("baseline_checkpoint_type", "legacy")
    if baseline_type not in ("legacy", "standard"):
        raise ValueError(f"Unsupported registered checkpoint type: {baseline_type}")
    for key, expected in (
        ("diffusion_steps", args.diffusion_steps),
        ("base_channels", args.diffusion_base_channels),
        ("time_dim", args.time_dim),
        ("spectral_hidden", args.spectral_hidden),
    ):
        actual = rx.get(key)
        if actual is not None and int(actual) != int(expected):
            raise ValueError(
                f"Registered/estimated predictor architecture mismatch: {key}={actual}, expected {expected}"
            )

    for key, expected in (
        ("max_translation", args.max_translation),
        ("max_rotation_deg", args.max_rotation_deg),
        ("max_local_px", args.max_local_px),
        ("control_grid", args.control_grid),
    ):
        actual = gx.get(key)
        if actual is not None and not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"CDRDI geometry metadata mismatch: {key}={actual}, expected {expected}")

    adapted_info = None
    if args.explicit_adapted_checkpoint:
        path = Path(args.explicit_adapted_checkpoint)
        record = _read_record(path)
        validate_adapted_record(record, est_d2, reference_sha256=_sha256(paths["estimated_diffusion"]),
                                geometry_sha256=_sha256(paths["geometry"]), args=args)
        adapted_info = {"path": str(path.resolve()), "sha256": _sha256(path),
                        "epoch": record.get("epoch"), "extra": record.get("extra", {})}

    return {
        "explicit_adapted": adapted_info,
        "geometry": {"path": str(paths["geometry"].resolve()), "sha256": _sha256(paths["geometry"]),
                     "epoch": geo.get("epoch"), "best_metric": geo.get("best_metric"), "extra": gx},
        "estimated_diffusion": {"path": str(paths["estimated_diffusion"].resolve()),
                                "sha256": _sha256(paths["estimated_diffusion"]),
                                "epoch": est_d2.get("epoch"), "best_metric": est_d2.get("best_metric"),
                                "extra": dx},
        "registered_diffusion": {"path": str(paths["registered_diffusion"].resolve()),
                                 "sha256": _sha256(paths["registered_diffusion"])},
        "registered_full_metadata": {"path": str(paths["registered_full_metadata"].resolve()),
                                     "sha256": _sha256(paths["registered_full_metadata"]),
                                     "extra": rx},
        "registered_baseline_type": baseline_type,
    }


def _resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    if name.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"{name} was requested but CUDA is not available")
        index = int(name.split(":", 1)[1])
        if index < 0 or index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested {name}, but only {torch.cuda.device_count()} CUDA device(s) are visible"
            )
        return torch.device(name)
    return torch.device(name)


def _make_generator(device: torch.device, seed: int):
    try:
        generator = torch.Generator(device=device)
    except TypeError:
        generator = torch.Generator(device=device.type)
    generator.manual_seed(int(seed))
    return generator


def _masked_metrics(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, scale: int):
    pred = pred.detach().float().clamp(0.0, 1.0)
    target = target.detach().float().clamp(0.0, 1.0)
    if mask.ndim != 4 or mask.shape[1] != 1:
        raise ValueError("metric mask must have shape Bx1xHxW")
    valid = mask[:, 0].bool()
    if int(valid.sum().item()) < 64:
        raise RuntimeError(f"Too few common valid pixels: {int(valid.sum().item())}")
    p = pred.permute(0, 2, 3, 1)[valid]
    t = target.permute(0, 2, 3, 1)[valid]

    error = p - t
    rmse = torch.sqrt(torch.mean(error.square())).item()
    psnr = 100.0 if rmse <= 1e-12 else 20.0 * math.log10(1.0 / rmse)

    pn = torch.linalg.vector_norm(p, dim=1)
    tn = torch.linalg.vector_norm(t, dim=1)
    spectral_valid = (pn > 1e-12) & (tn > 1e-12)
    if spectral_valid.any():
        cosine = (
            (p[spectral_valid] * t[spectral_valid]).sum(dim=1) /
            (pn[spectral_valid] * tn[spectral_valid]).clamp_min(1e-12)
        ).clamp(-1.0, 1.0)
        sam = torch.acos(cosine).mean().item() * (180.0 / math.pi)
    else:
        sam = 0.0

    p_band, t_band = p.transpose(0, 1), t.transpose(0, 1)
    rmse_band = torch.sqrt(torch.mean((p_band - t_band).square(), dim=1) + 1e-8)
    mean_target = t_band.mean(dim=1)
    ergas = (100.0 / float(scale)) * torch.sqrt(
        torch.mean((rmse_band / (mean_target + 1e-8)).square())
    ).item()

    pc = p_band - p_band.mean(dim=1, keepdim=True)
    tc = t_band - t_band.mean(dim=1, keepdim=True)
    cc_den = torch.sqrt((pc.square().sum(dim=1) * tc.square().sum(dim=1)).clamp_min(1e-16))
    cc = ((pc * tc).sum(dim=1) / cc_den).mean().item()

    pf, tf = p.reshape(-1), t.reshape(-1)
    mu_p, mu_t = pf.mean(), tf.mean()
    var_p, var_t = pf.var(unbiased=False), tf.var(unbiased=False)
    cov = ((pf - mu_p) * (tf - mu_t)).mean()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = (
        (2 * mu_p * mu_t + c1) * (2 * cov + c2) /
        ((mu_p.square() + mu_t.square() + c1) * (var_p + var_t + c2) + 1e-8)
    ).item()
    return {"PSNR": float(psnr), "SAM": float(sam), "SSIM": float(ssim),
            "ERGAS": float(ergas), "CC": float(cc), "RMSE": float(rmse)}


def _mean_metrics(rows: List[Dict[str, float]]):
    if not rows:
        raise ValueError("Cannot average an empty metric list")
    return {key: mean(float(row[key]) for row in rows) for key in rows[0]}


def _write_csv(path: Path, rows: List[Dict[str, object]]):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _build_registered_model(args, info, device, checkpoint_info):
    extra = checkpoint_info["registered_full_metadata"]["extra"]
    baseline_args = SimpleNamespace(
        diffusion_steps=args.diffusion_steps,
        base_channels=args.diffusion_base_channels,
        time_dim=args.time_dim,
        dropout=args.dropout,
        spectral_hidden=args.spectral_hidden,
        baseline_checkpoint_type=checkpoint_info["registered_baseline_type"],
        baseline_checkpoint=args.registered_checkpoint,
    )
    model = registered_pipeline._build_baseline(baseline_args, info, device)
    return model


@torch.no_grad()
def run(args):
    set_seed(args.seed)
    device = _resolve_device(args.device)
    checkpoint_info = _validate_checkpoints(args)

    cfg = pipeline._config(args)
    _, test_loader, info = pipeline.build_loaders(cfg)
    base_process = pipeline.build_progressive_process(cfg)
    p0 = base_process.operator
    srf = torch.as_tensor(info["srf_weights"], device=device, dtype=torch.float32)

    geometry_model, estimated_diffusion_model = pipeline._build_frozen_models(
        args, info, device
    )
    geometry_model.eval().requires_grad_(False)
    estimated_diffusion_model.eval().requires_grad_(False)
    registered_diffusion_model = _build_registered_model(
        args, info, device, checkpoint_info
    )
    registered_diffusion_model.eval().requires_grad_(False)
    adapted_model = None
    variants = list(VARIANTS)
    if args.explicit_adapted_checkpoint:
        from main import build_model
        from utils import load_checkpoint
        adapted_model = build_model(cfg, info, device)
        load_checkpoint(adapted_model, args.explicit_adapted_checkpoint,
                        map_location=str(device), load_optimizer=False)
        adapted_model.eval().requires_grad_(False)
        variants += ["Estimated + Explicit Registration + Adapted", "Oracle + Explicit Registration + Adapted"]

    print("=" * 100)
    print("PAVIAU CDRDI REGISTRATION / DEFORMATION-AWARE ABLATION")
    print("Unregistered synthetic observations; HPGC/GIGI disabled")
    print("Explicit registration: inverse-resample LR-HSI, then registered Raw-MSI Direct fusion")
    print("Deformation-aware: preserve LR-HSI and use A_{t,phi}=D_t o W_phi")
    print(f"Geometry source: CDRDI K={args.geometry_steps} estimate or synthetic oracle")
    print("Registered checkpoint:", args.registered_checkpoint)
    print("Estimated-geometry D2 checkpoint:", args.diffusion_checkpoint)
    print("CDRDI checkpoint:", args.geometry_checkpoint)
    print("Diffusion output (all arms):", args.diffusion_output)
    if adapted_model is not None:
        print("Explicit-adapted checkpoint:", args.explicit_adapted_checkpoint)
    print("=" * 100)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if adapted_model is None:
        (output / "contrasts.csv").unlink(missing_ok=True)
    case_path = output / "cases.jsonl"
    patch_rows: List[Dict[str, object]] = []
    case_rows: List[Dict[str, object]] = []
    max_samples = args.max_samples if args.max_samples > 0 else None

    with case_path.open("w", encoding="utf-8") as case_file:
        for sample_index, batch in enumerate(test_loader):
            if max_samples is not None and sample_index >= max_samples:
                break
            gt = batch["gt"].to(device=device, dtype=torch.float32, non_blocking=True)
            hr_msi = batch["hr_msi"].to(device=device, dtype=torch.float32, non_blocking=True)
            if gt.shape[0] != 1:
                raise ValueError("Evaluation requires batch_size=1 and one test patch per loader item")
            height, width = gt.shape[-2:]
            generator = _make_generator(device, args.seed + 70000)
            per_patch = {name: [] for name in variants}

            for case_index in range(args.cases):
                gt_phi = sample_synthetic_geometry(
                    height, width, device=device, dtype=gt.dtype, generator=generator,
                    max_translation=args.max_translation,
                    max_rotation_deg=args.max_rotation_deg,
                    max_local_px=args.max_local_px,
                    control_grid=args.control_grid,
                    min_jacobian=args.min_jacobian,
                )
                true_process = pipeline._process_from_geometry(base_process, gt_phi)
                observed = true_process.terminal_observation(gt)
                observed_hash = _tensor_sha256(observed)

                pred_rigid, pred_local = pipeline._estimate_geometry(
                    geometry_model, y_h=observed, hr_msi=hr_msi,
                    p0=p0, srf=srf, steps=args.geometry_steps,
                )

                est_registered_lr, est_valid, est_inv_diag = inverse_register_lr(
                    observed, pred_rigid, pred_local,
                    scale_ratio=args.scale_ratio,
                    iterations=args.inverse_iterations,
                    tolerance=args.inverse_tolerance,
                    valid_margin_lr=args.inverse_valid_margin_lr,
                    residual_tolerance=args.inverse_residual_tolerance,
                )
                oracle_rigid = torch.stack(
                    (gt_phi.dx, gt_phi.dy, gt_phi.theta_deg), dim=1
                )
                oracle_registered_lr, oracle_valid, oracle_inv_diag = inverse_register_lr(
                    observed, oracle_rigid, gt_phi.local_field,
                    scale_ratio=args.scale_ratio,
                    iterations=args.inverse_iterations,
                    tolerance=args.inverse_tolerance,
                    valid_margin_lr=args.inverse_valid_margin_lr,
                    residual_tolerance=args.inverse_residual_tolerance,
                )

                # The same valid pixels are used for every condition in this case.
                common_valid_lr = est_valid & oracle_valid
                common_valid_hr = F.interpolate(
                    common_valid_lr.float(), size=(height, width), mode="nearest"
                ) > 0.5
                valid_fraction = float(common_valid_hr.float().mean().item())

                # A1/B1: explicit post-acquisition LR-HSI registration, then registered fusion.
                est_reg_pred = registered_pipeline.reconstruct_from_terminal_lr(
                    registered_diffusion_model, base_process, est_registered_lr,
                    target_size=(height, width), hr_msi=hr_msi, output_mode=args.diffusion_output,
                )
                oracle_reg_pred = registered_pipeline.reconstruct_from_terminal_lr(
                    registered_diffusion_model, base_process, oracle_registered_lr,
                    target_size=(height, width), hr_msi=hr_msi, output_mode=args.diffusion_output,
                )

                # A2/B2: no explicit warp of the observed LR-HSI; geometry is
                # embedded in the progressive physical acquisition operator.
                est_process = pipeline._process_from_estimate(
                    base_process, pred_rigid, pred_local
                )
                oracle_process = pipeline._process_from_geometry(base_process, gt_phi)
                est_dwa_pred = pipeline.reconstruct_from_terminal_lr(
                    estimated_diffusion_model, est_process, observed,
                    target_size=(height, width), hr_msi=hr_msi, output_mode=args.diffusion_output,
                )
                oracle_dwa_pred = pipeline.reconstruct_from_terminal_lr(
                    estimated_diffusion_model, oracle_process, observed,
                    target_size=(height, width), hr_msi=hr_msi, output_mode=args.diffusion_output,
                )

                predictions = {
                    VARIANTS[0]: est_reg_pred,
                    VARIANTS[1]: oracle_reg_pred,
                    VARIANTS[2]: est_dwa_pred,
                    VARIANTS[3]: oracle_dwa_pred,
                }
                if adapted_model is not None:
                    for name, registered_lr in zip(variants[4:], (est_registered_lr, oracle_registered_lr)):
                        predictions[name] = pipeline.reconstruct_from_terminal_lr(
                            adapted_model, base_process, registered_lr,
                            target_size=(height, width), hr_msi=hr_msi,
                            output_mode=args.diffusion_output,
                        )
                geometry_epe = pipeline._geometry_epe(
                    height, width, gt_phi, pred_rigid, pred_local
                )
                case_metrics = {}
                for name, prediction in predictions.items():
                    metrics = _masked_metrics(prediction, gt, common_valid_hr, args.scale_ratio)
                    case_metrics[name] = metrics
                    per_patch[name].append(metrics)
                    row = {
                        "sample": sample_index + 1,
                        "case": case_index + 1,
                        "variant": name,
                        "diffusion_output": args.diffusion_output,
                        **metrics,
                        "valid_hr_fraction": valid_fraction,
                        "observed_sha256": observed_hash,
                    }
                    case_rows.append(row)
                    case_file.write(json.dumps({
                        **row,
                        "geometry_epe_mean_hr_px": geometry_epe,
                        "estimated_inverse_registration": est_inv_diag,
                        "oracle_inverse_registration": oracle_inv_diag,
                        "estimated_rigid": pred_rigid[0].detach().cpu().tolist(),
                        "oracle_rigid": oracle_rigid[0].detach().cpu().tolist(),
                    }, ensure_ascii=False, allow_nan=False) + "\n")

                print(
                    f"sample={sample_index+1:03d} case={case_index+1:02d} "
                    f"valid={valid_fraction:.3f} EPE={geometry_epe:.4f}px "
                    f"EST_REG_PSNR={case_metrics[VARIANTS[0]]['PSNR']:.4f} "
                    f"ORACLE_REG_PSNR={case_metrics[VARIANTS[1]]['PSNR']:.4f} "
                    f"EST_DWA_PSNR={case_metrics[VARIANTS[2]]['PSNR']:.4f} "
                    f"ORACLE_DWA_PSNR={case_metrics[VARIANTS[3]]['PSNR']:.4f}",
                    flush=True,
                )
                if adapted_model is not None:
                    print(f"  EXPLICIT_ADAPTED_ORACLE_PSNR={case_metrics[variants[5]]['PSNR']:.4f}", flush=True)

            for name in variants:
                patch_rows.append({
                    "sample": sample_index + 1,
                    "variant": name,
                    **_mean_metrics(per_patch[name]),
                })

    if not patch_rows:
        raise RuntimeError("No PaviaU test patches were evaluated")

    summary = []
    for name in variants:
        rows = [r for r in patch_rows if r["variant"] == name]
        summary.append({"Variant": name,
                        "Geometry": "Oracle" if name.startswith("Oracle") else "Estimated",
                        "Strategy": "Explicit registration" if "Explicit Registration" in name else "Deformation-aware",
                        "Predictor": "Adapted" if "Adapted" in name or "Deformation-aware" in name else "Registered",
                        "diffusion_output": args.diffusion_output, **_mean_metrics([
            {key: float(r[key]) for key in METRICS} for r in rows
        ])})

    _write_csv(output / "summary.csv", [
        {key: r[key] for key in ("Variant", "Geometry", "Strategy", "Predictor", "PSNR", "SAM", "diffusion_output")}
        for r in summary
    ])
    _write_csv(output / "summary_extended.csv", summary)
    _write_csv(output / "per_patch.csv", patch_rows)
    _write_csv(output / "per_case.csv", case_rows)
    if adapted_model is not None:
        by_name = {row["Variant"]: row for row in summary}
        contrasts = []
        for source in ("Estimated", "Oracle"):
            explicit_registered = by_name[f"{source} + Explicit Registration"]
            explicit_adapted = by_name[f"{source} + Explicit Registration + Adapted"]
            deform_adapted = by_name[f"{source} + Deformation-aware"]
            contrasts.append({
                "Geometry": source,
                "Explicit_Registered_PSNR": explicit_registered["PSNR"],
                "Explicit_Adapted_PSNR": explicit_adapted["PSNR"],
                "DeformationAware_Adapted_PSNR": deform_adapted["PSNR"],
                "Adaptation_gain_dB": explicit_adapted["PSNR"] - explicit_registered["PSNR"],
                "Strategy_gain_dB": deform_adapted["PSNR"] - explicit_adapted["PSNR"],
                "Total_gain_dB": deform_adapted["PSNR"] - explicit_registered["PSNR"],
                "diffusion_output": args.diffusion_output,
            })
        _write_csv(output / "contrasts.csv", contrasts)

    manifest = {
        "protocol_id": "PaviaU-CDRDI-registration-vs-deformation-aware-v2",
        "diffusion_output": args.diffusion_output,
        "variants": variants,
        "explicit_adapted": checkpoint_info["explicit_adapted"],
        "checkpoint_selection_note": "Reference Stage-2D and explicit adaptation use the reference validation output mode; final output mode is applied uniformly to every arm.",
        "dataset": "PaviaU",
        "scale_ratio": args.scale_ratio,
        "registration": "synthetic unregistered acquisitions",
        "hpgc_refiner": False,
        "factorial_design": {
            "geometry_source": ["CDRDI-estimated", "synthetic-oracle"],
            "predictor_adaptation": ["registered baseline", "strategy-specific Stage-2D adaptation"],
            "fusion_strategy": ["explicit-LR-HSI-registration", "deformation-aware-physical-operator"],
        },
        "explicit_registration": {
            "method": "inverse-resample observed LR-HSI with phi^{-1} on LR grid",
            "geometry_scaling": "HR displacement fields sampled at area-averaged LR pixel centers with align_corners=False, then divided by scale_ratio; translations divided by scale_ratio; rotation unchanged",
            "inverse_solver": "fixed-point inversion of p + u(p) = R^{-1}(q-c-d)+c",
            "iterations": args.inverse_iterations,
            "valid_margin_lr": args.inverse_valid_margin_lr,
            "note": "Post-acquisition resampling is approximate because blur/downsampling precede explicit LR-grid registration.",
            "diffusion_checkpoint": args.registered_checkpoint,
        },
        "deformation_aware": {
            "method": "A_{t,phi}=D_t o W_phi with no explicit LR-HSI warp",
            "diffusion_checkpoint": args.diffusion_checkpoint,
        },
        "same_synthetic_observation_per_case": True,
        "same_valid_evaluation_mask_for_all_conditions": True,
        "valid_mask": "intersection of estimated/oracle inverse-map support, excluding configured LR boundary margin",
        "case_schedule": "sample_synthetic_geometry with seed reset to seed+70000 per test patch",
        "aggregation": "mean over cases within each patch, then equal-weight mean over test patches",
        "args": vars(args),
        "checkpoints": checkpoint_info,
        "summary": summary,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n=== PAVIAU CDRDI REGISTRATION ABLATION SUMMARY ===")
    for row in summary:
        print(
            f"{row['Variant']:<38} "
            f"PSNR={row['PSNR']:.6f} SAM={row['SAM']:.6f} "
            f"SSIM={row['SSIM']:.6f} ERGAS={row['ERGAS']:.6f}"
        )
    print("CSV:", output / "summary.csv")
    print("Extended CSV:", output / "summary_extended.csv")
    print("Per-patch CSV:", output / "per_patch.csv")
    print("Per-case CSV:", output / "per_case.csv")
    if adapted_model is not None:
        print("Paired adaptation/strategy gains:", output / "contrasts.csv")
    print("Case details:", case_path)
    print("Manifest:", output / "manifest.json")


def main():
    args = parse_args()
    if args.cases < 1 or args.geometry_steps < 1:
        raise ValueError("--cases and --geometry_steps must be >=1")
    if args.inverse_iterations < 1 or args.inverse_valid_margin_lr < 0:
        raise ValueError("Invalid inverse registration settings")
    if args.batch_size != 1:
        raise ValueError("Evaluation requires --batch_size 1")
    if args.dry_run:
        info = _validate_checkpoints(args)
        print(json.dumps({
            "dataset": args.dataset,
            "geometry_checkpoint": info["geometry"]["path"],
            "estimated_diffusion_checkpoint": info["estimated_diffusion"]["path"],
            "registered_checkpoint": info["registered_diffusion"]["path"],
            "registered_baseline_type": info["registered_baseline_type"],
            "explicit_adapted_checkpoint": info["explicit_adapted"],
            "diffusion_output": args.diffusion_output,
            "output_dir": args.output_dir,
        }, ensure_ascii=False, indent=2))
        print("DRY_RUN_OK: checkpoints and metadata validated; data/models not loaded.")
        return

    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()) and not args.overwrite_output:
        raise FileExistsError(
            f"Output directory is nonempty: {output}. Choose a new output directory "
            "or pass --overwrite_output to replace its result files."
        )
    run(args)


if __name__ == "__main__":
    main()
