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
    parser.add_argument("--rescore_only", action="store_true",
        help="Add SAM_HIGH/SAM_LOW from completed saved NPZs; no inference or checkpoint loading")
    parser.add_argument("--diffusion_outputs", "--diffusion_output", nargs="+",
        choices=("state", "terminal_correction"), default=["state", "terminal_correction"])
    parser.add_argument("--residual_refiner_checkpoint", default="",
        help="Optional mixed matched Residual control; currently terminal_correction only")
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
    if len(set(args.diffusion_outputs)) != len(args.diffusion_outputs):
        raise ValueError("diffusion_outputs must be distinct")
    if args.residual_refiner_checkpoint and args.diffusion_outputs != ["terminal_correction"]:
        raise ValueError("Residual control currently requires --diffusion_output terminal_correction")
    return args


def refiner_roles(args):
    roles = [(mode, "state_refiner" if mode == "state" else "terminal_refiner", "full")
             for mode in args.diffusion_outputs]
    if args.residual_refiner_checkpoint:
        roles.append(("terminal_correction", "residual_refiner", "residual"))
    return roles


def validate_refiner_records(args, records):
    """Reject mode swaps and recorded backbone/geometry changes between arms."""
    from compare_terminal_outputs import validate_comparison_checkpoints
    validate_comparison_checkpoints(args, records)
    for mode, role, variant in refiner_roles(args):
        extra = records[role].get("extra", {})
        if role == "residual_refiner" and extra.get("matched_full_checkpoint_sha256"):
            if extra["matched_full_checkpoint_sha256"] != records["terminal_refiner"]["sha256"]:
                raise ValueError("Residual control was budget-matched to a different mixed Full checkpoint")
        actual_mode = extra.get("diffusion_output", "state")
        if actual_mode != mode:
            raise ValueError(f"{role} diffusion_output={actual_mode!r}; expected {mode!r}. Use separately matched trained weights.")
        if extra.get("variant", "full") != variant:
            raise ValueError(f"{role} expected refiner variant={variant}")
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
    paths = {"state_refiner": args.state_refiner_checkpoint, "terminal_refiner": args.terminal_refiner_checkpoint,
             "residual_refiner": args.residual_refiner_checkpoint}
    counts = {}
    reports = {}
    for mode, role, variant in refiner_roles(args):
        model_args = copy(args)
        model_args.diffusion_output = mode
        model_args.variant = variant
        model = pipeline._build_refiner(model_args, info, device)
        pipeline._load_training_checkpoint(model, paths[role], device)
        model.eval().requires_grad_(False)
        refiners[role] = model
        counts[role] = sum(p.numel() for p in model.parameters())
        if variant == "residual":
            reports[role] = model.parameter_report()
    if args.residual_refiner_checkpoint:
        relative = abs(counts["residual_refiner"] - counts["terminal_refiner"]) / counts["terminal_refiner"]
        if relative > 0.001:
            raise ValueError("Residual and Full HPGC parameter counts differ by more than 0.1%")

    def build(pair, msi, observed, acquisition):
        corrected, _ = terminal_residual_correction(
            pair["state_x0"], pair["last_prediction"], pair["terminal_state"], acquisition)
        heterogeneity = pipeline.ranked_msi_heterogeneity(msi)
        results = {}
        for mode in args.diffusion_outputs:
            base = pair["state_x0"] if mode == "state" else corrected
            results[mode + "_without_hpgc"] = base
            # Recompute for EACH base: the correction changes the observation
            # residual and its tangent projection. Never reuse state R_phy.
            residual = pipeline._physical_residual(acquisition, projector, observed, base)
            if args.residual_refiner_checkpoint:
                results[mode + "_with_residual"] = refiners["residual_refiner"](base, msi, residual, heterogeneity)
            role = "state_refiner" if mode == "state" else "terminal_refiner"
            results[mode + "_with_hpgc"] = refiners[role](base, msi, residual, heterogeneity)
        return results

    build.parameter_counts = {}
    for mode in args.diffusion_outputs:
        build.parameter_counts[mode + "_without_hpgc"] = 0
        build.parameter_counts[mode + "_with_hpgc"] = counts["state_refiner" if mode == "state" else "terminal_refiner"]
        if args.residual_refiner_checkpoint:
            build.parameter_counts[mode + "_with_residual"] = counts["residual_refiner"]
    build.parameter_reports = reports
    return build


def write_reports(output, summary, rows, parameter_counts=None):
    compact = []
    for row in summary:
        is_residual = row["output"] == "terminal_correction_with_residual"
        mode, enabled = ("terminal_correction", False) if is_residual else OUTPUTS[row["output"]]
        group = [r for r in rows if r["output"] == row["output"]]
        compact.append({
            "Condition": "warp", "Diffusion_output": mode, "HPGC": "on" if enabled else "off",
            "Refiner": "Residual Refiner (matched)" if is_residual else ("HPGC-Refiner" if enabled else "None"),
            "Params_refiner": (parameter_counts or {}).get(row["output"]),
            **{metric: row["full_" + metric] for metric in METRICS},
            "SAM_HIGH": row["SAM_HIGH"], "SAM_LOW": row["SAM_LOW"],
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
        for mode in dict.fromkeys(OUTPUTS[r["output"]][0] for r in summary if r["output"] in OUTPUTS):
            before = indexed[sample, case, mode + "_without_hpgc"]
            after = indexed[sample, case, mode + "_with_hpgc"]
            paired.append({"sample": sample, "case": case, "Diffusion_output": mode,
                "PSNR_gain_dB": after["full_PSNR"] - before["full_PSNR"],
                "SAM_reduction_deg": before["full_SAM"] - after["full_SAM"],
                "SAM_HIGH_reduction_deg": before["SAM_HIGH"] - after["SAM_HIGH"],
                "SAM_LOW_reduction_deg": before["SAM_LOW"] - after["SAM_LOW"],
                "ERGAS_reduction": before["full_ERGAS"] - after["full_ERGAS"],
                "E_H_change": after["E_H"] - before["E_H"],
                "E_M_change": after["E_M"] - before["E_M"]})
    endpoint.write_csv(output / "paired_hpgc_changes.csv", paired)
    gains = []
    for mode in dict.fromkeys(r["Diffusion_output"] for r in paired):
        group = [r for r in paired if r["Diffusion_output"] == mode]
        gains.append({"Diffusion_output": mode, "Observations": len(group),
            **{key: mean(r[key] for r in group) for key in ("PSNR_gain_dB", "SAM_reduction_deg", "SAM_HIGH_reduction_deg", "SAM_LOW_reduction_deg", "ERGAS_reduction", "E_H_change", "E_M_change")},
            "PSNR_improved_fraction": mean(r["PSNR_gain_dB"] > 0 for r in group),
            "SAM_improved_fraction": mean(r["SAM_reduction_deg"] > 0 for r in group)})
    endpoint.write_csv(output / "hpgc_gains.csv", gains)
    if any(r["output"] == "terminal_correction_with_residual" for r in summary):
        residual_contrasts = []
        for sample, case in dict.fromkeys((r["sample"], r["case"]) for r in rows):
            cnn = indexed[sample, case, "terminal_correction_with_residual"]
            hpgc = indexed[sample, case, "terminal_correction_with_hpgc"]
            residual_contrasts.append({"sample": sample, "case": case,
                "HPGC_minus_Residual_PSNR_dB": hpgc["full_PSNR"] - cnn["full_PSNR"],
                "Residual_minus_HPGC_SAM_deg": cnn["full_SAM"] - hpgc["full_SAM"],
                "Residual_minus_HPGC_SAM_HIGH_deg": cnn["SAM_HIGH"] - hpgc["SAM_HIGH"],
                "Residual_minus_HPGC_SAM_LOW_deg": cnn["SAM_LOW"] - hpgc["SAM_LOW"],
                "Residual_minus_HPGC_ERGAS": cnn["full_ERGAS"] - hpgc["full_ERGAS"]})
        endpoint.write_csv(output / "paired_hpgc_vs_residual.csv", residual_contrasts)
    print("\n=== WARP HPGC OFF/ON ABLATION ===", flush=True)
    for row in compact:
        print(f"{row['Diffusion_output']:<20} {row['Refiner']:<28} PSNR={row['PSNR']:.6f} "
              f"SAM={row['SAM']:.6f} SAM_HIGH={row['SAM_HIGH']:.6f} SAM_LOW={row['SAM_LOW']:.6f} "
              f"ERGAS={row['ERGAS']:.6f}", flush=True)
    print("COMPARISON_CSV", (output / "comparison.csv").resolve(), flush=True)


def read_metric_rows(path):
    import csv
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    numeric = set(METRICS) | {"PSNR", "SAM", "SAM_HIGH", "SAM_LOW", "ERGAS", "E_H", "E_M"}
    for row in rows:
        for key in list(row):
            if key.startswith("full_") or key in numeric:
                row[key] = float(row[key])
    return rows


def region_definition(fraction):
    return {"fraction": fraction, "heterogeneity": "ranked_msi_heterogeneity(HR-MSI)",
            "spatial_support": "existing HPGC _region_sam: remove one-pixel border; NOT the physical-overlap ROI",
            "selection": "upper/lower quantile thresholds after finite spectral-angle/heterogeneity filtering; ties included",
            "units": "degrees", "implementation": "train_innovation3_gigi_cdrdi._region_sam"}


def rescore_regions(args):
    """Read saved reconstructions only; never load or run learned models."""
    import numpy as np
    import torch
    import train_innovation3_gigi_cdrdi as pipeline
    output = Path(args.output_dir).resolve()
    manifest = json.loads((output / "manifest.json").read_text())
    if not manifest.get("complete") or manifest.get("protocol") != "warp-hpgc-output-ablation-v1":
        raise ValueError("rescore_only requires a completed ablate_warp_hpgc run")
    print(f"RESCORE_ONLY saved_protocol={manifest['args'].get('protocol', 'legacy')} "
          f"region_fraction={args.region_fraction}; saved observations and output modes are reused", flush=True)
    traces = json.loads((output / "traces.json").read_text())
    summary = manifest["summary"]
    names = [r["output"] for r in summary]
    rows = read_metric_rows(output / "per_sample.csv")
    indexed = {(r["condition"], int(r["sample"]), int(r["case"]), r["output"]): r for r in rows}
    expected = {(t["condition"], int(t["sample"]), int(t["case"]), name) for t in traces for name in names}
    if not traces or len(indexed) != len(rows) or set(indexed) != expected:
        raise ValueError("Saved per-sample coverage differs from completed trace/summary")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; pass --device cpu for archive rescoring")
    with torch.no_grad():
        for trace in traces:
            archive = (output / trace["archive"]).resolve()
            archive.relative_to(output)
            with np.load(archive, allow_pickle=False) as saved:
                gt = torch.from_numpy(saved["gt"].copy()).to(device)
                msi = torch.from_numpy(saved["hr_msi"].copy()).to(device)
                if endpoint.tensor_hash(gt) != trace["gt_sha256"] or endpoint.tensor_hash(msi) != trace["msi_sha256"]:
                    raise ValueError("Saved GT/MSI hash mismatch; cannot rescore regions")
                h = pipeline.ranked_msi_heterogeneity(msi)
                for name in names:
                    prediction = torch.from_numpy(saved[name].copy()).to(device)
                    if prediction.shape != gt.shape or not torch.isfinite(prediction).all():
                        raise ValueError(f"Invalid saved reconstruction: {archive}: {name}")
                    high, low = pipeline._region_sam(prediction, gt, h, args.region_fraction)
                    indexed[trace["condition"], int(trace["sample"]), int(trace["case"]), name].update(SAM_HIGH=high, SAM_LOW=low)
            print(f"RESCORE_SAM_REGIONS sample={trace['sample']} case={trace['case']}", flush=True)
    for row in summary:
        selected = [r for r in rows if r["condition"] == row["condition"] and r["output"] == row["output"]]
        row.update({key: mean(r[key] for r in selected) for key in ("SAM_HIGH", "SAM_LOW")})
    endpoint.write_csv(output / "per_sample.csv", rows)
    endpoint.write_csv(output / "summary.csv", summary)
    write_reports(output, summary, rows, manifest.get("refiner_parameters"))
    manifest.update(summary=summary, region_sam=region_definition(args.region_fraction), regions_rescored=True)
    manifest["args"]["region_fraction"] = args.region_fraction
    endpoint.write_json(output / "manifest.json", manifest)


def main(argv=None):
    args = parse_args(argv)
    if args.rescore_only and not args.dry_run:
        return rescore_regions(args)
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
    all_paths = {"state_refiner": args.state_refiner_checkpoint, "terminal_refiner": args.terminal_refiner_checkpoint,
                 "residual_refiner": args.residual_refiner_checkpoint}
    paths = {"geometry": args.geometry_checkpoint, "diffusion": args.diffusion_checkpoint,
             **{role: all_paths[role] for _, role, _ in refiner_roles(args)}}
    for role, path in paths.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing selected {role}: {path}; use its mode-matched mixed-training checkpoint")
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
        "full_test_samples": len(loader.dataset), "outputs": list(builder.parameter_counts),
        "refiner_parameters": builder.parameter_counts, "parameter_match": builder.parameter_reports,
        "paired": "One common reverse trajectory and estimated geometry per observation; mode-matched frozen refiners; no GT to endpoint builder",
        "sampling": "Shared diagnose_diffusion_endpoint sampler; legacy seed+70000 per patch or explicit main_table multiseed protocol",
        "scoring": "full_* are full-frame repository metrics; ROI and un-clipped E_H/E_M share endpoint-independent masks",
        "region_sam": region_definition(args.region_fraction),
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
    rows = read_metric_rows(output / "per_sample.csv")
    write_reports(output, summary, rows, builder.parameter_counts)
    manifest.update(complete=True, summary=summary)
    endpoint.write_json(output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
