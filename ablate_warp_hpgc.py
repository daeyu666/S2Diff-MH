"""Warp-only 2x2 ablation: state/Terminal Correction x HPGC off/on.

One common diffusion trajectory per observation. The two HPGC models are
loaded from their respective output-mode-matched mixed-training checkpoints.
"""
import json
import subprocess
from copy import copy
from pathlib import Path
from statistics import mean, stdev

import diagnose_diffusion_endpoint as endpoint


OUTPUTS = {
    "state_without_hpgc": ("state", False),
    "state_with_hpgc": ("state", True),
    "terminal_correction_without_hpgc": ("terminal_correction", False),
    "terminal_correction_with_hpgc": ("terminal_correction", True),
}
METRICS = ("PSNR", "SAM", "ERGAS", "SSIM", "CC", "RMSE")


def _add_arguments(parser):
    parser.add_argument("--state_refiner_checkpoint",
        default="./checkpoints/innovation3_gigi_cdrdi/PaviaU_innovation3_gigi_cdrdi_full_k9_150ep.pth")
    parser.add_argument("--terminal_refiner_checkpoint",
        default="./checkpoints/innovation3_gigi_cdrdi/PaviaU_innovation3_gigi_cdrdi_full_k9_150ep_terminal_correction.pth")


def parse_args(argv=None):
    args = endpoint.parse_args(argv, description=__doc__, configure_parser=_add_arguments, defaults={
        "geometry_checkpoint": "./checkpoints/cdrdi_stage1/PaviaU_recursive_k6_finalonly_500ep_lr1e4.pth",
        "diffusion_checkpoint": "./checkpoints/cdrdi_stage2/PaviaU_estimated_deform_diffusion_k9_60ep.pth",
        "conditions": ["warp"], "cases": 10, "max_samples": 0,
        "output_dir": "outputs/ablation_warp_hpgc/PaviaU_state_and_terminal_correction",
    })
    if args.conditions != ["warp"]:
        raise ValueError("This ablation evaluates Warp only; use --conditions warp")
    if args.refiner_checkpoint:
        raise ValueError("Use --state_refiner_checkpoint and --terminal_refiner_checkpoint separately")
    if args.variant != "full":
        raise ValueError("The HPGC off/on ablation requires --variant full")
    return args


def validate_refiner_records(args, records):
    """Reject mode swaps and recorded backbone/geometry changes between arms."""
    from compare_terminal_outputs import validate_comparison_checkpoints
    validate_comparison_checkpoints(args, records)
    for mode, role in (("state", "state_refiner"), ("terminal_correction", "terminal_refiner")):
        extra = records[role].get("extra", {})
        actual_mode = extra.get("diffusion_output", "state")
        if actual_mode != mode:
            raise ValueError(f"{role} diffusion_output={actual_mode!r}; expected {mode!r}. Use separately matched trained weights.")
        if extra.get("variant", "full") != "full":
            raise ValueError(f"{role} is not a full HPGC refiner")
        for key, expected in (("geometry_checkpoint", args.geometry_checkpoint),
                              ("diffusion_checkpoint", args.diffusion_checkpoint)):
            recorded = extra.get(key)
            if not recorded:
                raise ValueError(f"{role} lacks mixed-training {key} metadata; use its Warp/mixed-trained checkpoint")
            if recorded and Path(str(recorded)).name != Path(expected).name:
                raise ValueError(f"{role} was trained with another {key}: {recorded}")
            recorded_hash = extra.get(key + "_sha256")
            source_role = key.removesuffix("_checkpoint")
            if recorded_hash and recorded_hash != records[source_role]["sha256"]:
                raise ValueError(f"{role} source content mismatch: {key}")
        for key in ("geometry_steps", "diffusion_steps", "refine_hidden", "heads", "disable_tangent",
                    "diffusion_base_channels", "time_dim", "spectral_hidden", "dropout", "scale_ratio",
                    "srf_interp", "mtf_nyquist", "psf_truncate", "max_translation", "max_rotation_deg",
                    "max_local_px", "control_grid", "min_jacobian"):
            if key in extra and extra[key] != getattr(args, key):
                raise ValueError(f"{role} configuration mismatch: {key}={extra[key]!r}, requested={getattr(args,key)!r}")


def build_endpoint_builder(args, info, device):
    import train_innovation3_gigi_cdrdi as pipeline
    from innovation1 import terminal_residual_correction
    projector = pipeline._build_projector(args, info, device)
    refiners = {}
    for mode, path in (("state", args.state_refiner_checkpoint),
                       ("terminal_correction", args.terminal_refiner_checkpoint)):
        model_args = copy(args)
        model_args.diffusion_output = mode
        model = pipeline._build_refiner(model_args, info, device)
        pipeline._load_training_checkpoint(model, path, device)
        model.eval().requires_grad_(False)
        refiners[mode] = model

    def build(pair, msi, observed, acquisition):
        corrected, _ = terminal_residual_correction(
            pair["state_x0"], pair["last_prediction"], pair["terminal_state"], acquisition)
        heterogeneity = pipeline.ranked_msi_heterogeneity(msi)
        results = {}
        for mode, base in (("state", pair["state_x0"]), ("terminal_correction", corrected)):
            results[mode + "_without_hpgc"] = base
            # Recompute for EACH base: the correction changes the observation
            # residual and its tangent projection. Never reuse state R_phy.
            residual = pipeline._physical_residual(acquisition, projector, observed, base)
            results[mode + "_with_hpgc"] = refiners[mode](base, msi, residual, heterogeneity)
        return results

    return build


def write_reports(output, summary, rows):
    compact = []
    for row in summary:
        mode, enabled = OUTPUTS[row["output"]]
        group = [r for r in rows if r["output"] == row["output"]]
        compact.append({
            "Condition": "warp", "Diffusion_output": mode, "HPGC": "on" if enabled else "off",
            **{metric: row["full_" + metric] for metric in METRICS},
            "E_H": row["E_H"], "E_M": row["E_M"],
            "ROI_PSNR": row["PSNR"], "ROI_SAM": row["SAM"], "ROI_ERGAS": row["ERGAS"],
            "Patches": row["patches"], "Cases_per_patch": row["cases_per_patch"],
            "PSNR_std_between_observations": stdev(r["full_PSNR"] for r in group) if len(group) > 1 else None,
            "SAM_std_between_observations": stdev(r["full_SAM"] for r in group) if len(group) > 1 else None,
        })
    endpoint.write_csv(output / "comparison.csv", compact)
    indexed = {(r["sample"], r["case"], r["output"]): r for r in rows}
    paired = []
    for sample, case in dict.fromkeys((r["sample"], r["case"]) for r in rows):
        for mode in ("state", "terminal_correction"):
            before = indexed[sample, case, mode + "_without_hpgc"]
            after = indexed[sample, case, mode + "_with_hpgc"]
            paired.append({"sample": sample, "case": case, "Diffusion_output": mode,
                "PSNR_gain_dB": after["full_PSNR"] - before["full_PSNR"],
                "SAM_reduction_deg": before["full_SAM"] - after["full_SAM"],
                "ERGAS_reduction": before["full_ERGAS"] - after["full_ERGAS"],
                "E_H_change": after["E_H"] - before["E_H"],
                "E_M_change": after["E_M"] - before["E_M"]})
    endpoint.write_csv(output / "paired_hpgc_changes.csv", paired)
    gains = []
    for mode in ("state", "terminal_correction"):
        group = [r for r in paired if r["Diffusion_output"] == mode]
        gains.append({"Diffusion_output": mode, "Observations": len(group),
            **{key: mean(r[key] for r in group) for key in ("PSNR_gain_dB", "SAM_reduction_deg", "ERGAS_reduction", "E_H_change", "E_M_change")},
            "PSNR_improved_fraction": mean(r["PSNR_gain_dB"] > 0 for r in group),
            "SAM_improved_fraction": mean(r["SAM_reduction_deg"] > 0 for r in group)})
    endpoint.write_csv(output / "hpgc_gains.csv", gains)
    print("\n=== WARP HPGC OFF/ON ABLATION ===", flush=True)
    for row in compact:
        print(f"{row['Diffusion_output']:<20} HPGC={row['HPGC']:<3} PSNR={row['PSNR']:.6f} "
              f"SAM={row['SAM']:.6f} ERGAS={row['ERGAS']:.6f}", flush=True)
    print("COMPARISON_CSV", (output / "comparison.csv").resolve(), flush=True)


def main(argv=None):
    args = parse_args(argv)
    print(json.dumps(vars(args), ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()) and not args.overwrite_output:
        raise FileExistsError(f"Nonempty output directory: {output}; choose another or pass --overwrite_output")
    import torch
    import train_innovation3_gigi_cdrdi as pipeline
    from diagnose_terminal_residual_correction import oracle_controls as corrected_controls
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; pass --device cpu")
    with torch.no_grad():
        controls = endpoint.oracle_controls() + [{"stage": "terminal_correction", **r} for r in corrected_controls()]
    if args.oracle_only:
        output.mkdir(parents=True, exist_ok=True)
        endpoint.write_json(output / "oracle_controls.json", controls)
        return
    paths = {"geometry": args.geometry_checkpoint, "diffusion": args.diffusion_checkpoint,
             "state_refiner": args.state_refiner_checkpoint, "terminal_refiner": args.terminal_refiner_checkpoint}
    for role, path in paths.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing {role}: {path}; both mode-matched mixed-training refiners are required")
    records = {role: endpoint.checkpoint_record(path, args.dataset) for role, path in paths.items()}
    validate_refiner_records(args, records)
    pipeline.set_seed(args.seed)
    cfg = pipeline._config(args)
    _, loader, info = pipeline.build_loaders(cfg)
    process = pipeline.build_progressive_process(cfg)
    geometry, diffusion = pipeline._build_frozen_models(args, info, device)
    srf = torch.as_tensor(info["srf_weights"], device=device, dtype=torch.float32)
    builder = build_endpoint_builder(args, info, device)

    def estimate(observed, msi):
        return pipeline._estimate_geometry(geometry, y_h=observed, hr_msi=msi,
            p0=process.operator, srf=srf, steps=args.geometry_steps)

    try:
        source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        source_commit = None
    manifest = {"complete": False, "protocol": "warp-hpgc-output-ablation-v1", "args": vars(args),
        "checkpoints": records, "source_commit": source_commit, "torch_version": str(torch.__version__),
        "srf_sha256": endpoint.tensor_hash(srf), "test_protocol": str(info.get("protocol", "")),
        "full_test_samples": len(loader.dataset), "outputs": OUTPUTS,
        "paired": "One common reverse trajectory and estimated geometry per observation; mode-matched frozen refiners; no GT to endpoint builder",
        "sampling": "Shared diagnose_diffusion_endpoint sampler; legacy seed+70000 per patch or explicit main_table multiseed protocol",
        "scoring": "full_* are full-frame repository metrics; ROI and un-clipped E_H/E_M share endpoint-independent masks",
        "physical_residual": "Recomputed separately from each output before its own HPGC call",
        "predictor_calls_per_observation": args.diffusion_steps,
        "cross_mode_interpretation": "Within-mode on/off isolates adding its trained refiner; cross-mode full results change both base output and matched refiner weights",
        "oracle_controls": controls}
    output.mkdir(parents=True, exist_ok=True)
    endpoint.write_json(output / "manifest.json", manifest)
    endpoint.write_json(output / "oracle_controls.json", controls)
    with torch.no_grad():
        summary = endpoint.run_diagnostic(args, loader.dataset, process, diffusion, estimate, srf, device,
                                         endpoint_builder=builder)
    with (output / "per_sample.csv").open(encoding="utf-8") as handle:
        import csv
        rows = list(csv.DictReader(handle))
    numeric = set(METRICS) | {"PSNR", "SAM", "ERGAS", "E_H", "E_M"}
    for row in rows:
        for key in list(row):
            if key.startswith("full_") or key in numeric:
                row[key] = float(row[key])
    write_reports(output, summary, rows)
    manifest.update(complete=True, summary=summary)
    endpoint.write_json(output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
