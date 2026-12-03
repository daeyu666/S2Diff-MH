"""Registered/Warp comparison of reverse state, P1 and Terminal Correction.

No HPGC refiner, training or production-default changes. All three outputs
share a single reverse trajectory and the same adapted predictor checkpoint.
"""
from pathlib import Path


LABELS = {"state_x0": "Original reverse output", "last_prediction": "P1", "corrected_x0": "Terminal Correction"}
METRICS = ("PSNR", "SAM", "ERGAS", "SSIM", "CC", "RMSE")


def parse_args(argv=None):
    from diagnose_diffusion_endpoint import parse_args as endpoint_args
    args = endpoint_args(argv, description=__doc__, defaults={
        "geometry_checkpoint": "./checkpoints/cdrdi_stage1/PaviaU_recursive_k6_finalonly_500ep_lr1e4.pth",
        "diffusion_checkpoint": "./checkpoints/cdrdi_stage2/PaviaU_estimated_deform_diffusion_k9_60ep.pth",
        "output_dir": "outputs/terminal_output_comparison/PaviaU",
        "cases": 10, "max_samples": 0,
    })
    if args.refiner_checkpoint:
        raise ValueError("This ablation excludes HPGC-Refiner; omit --refiner_checkpoint")
    args.compare_terminal_outputs = True
    return args


def validate_comparison_checkpoints(args, records):
    """Check available training metadata before running a different backbone/operator."""
    extra = records["diffusion"].get("extra", {})
    geometry_path = extra.get("geometry_checkpoint")
    if geometry_path and Path(geometry_path).name != Path(args.geometry_checkpoint).name:
        raise ValueError("Diffusion was adapted with a different CDRDI checkpoint: " + str(geometry_path))
    geometry_hash = extra.get("geometry_checkpoint_sha256")
    if geometry_hash and geometry_hash != records["geometry"]["sha256"]:
        raise ValueError("CDRDI content differs from the diffusion adaptation record")
    for key, supplied in (
        ("geometry_steps", args.geometry_steps), ("geometry_base_channels", args.geometry_base_channels),
        ("base_channels", args.diffusion_base_channels), ("time_dim", args.time_dim),
        ("spectral_hidden", args.spectral_hidden), ("dropout", args.dropout),
        ("diffusion_steps", args.diffusion_steps), ("scale_ratio", args.scale_ratio),
        ("srf_interp", args.srf_interp), ("mtf_nyquist", args.mtf_nyquist),
        ("psf_truncate", args.psf_truncate), ("control_grid", args.control_grid),
        ("max_translation", args.max_translation), ("max_rotation_deg", args.max_rotation_deg),
        ("max_local_px", args.max_local_px), ("min_jacobian", args.min_jacobian),
    ):
        if key in extra and extra[key] != supplied:
            raise ValueError(f"Diffusion checkpoint configuration mismatch: {key}={extra[key]!r}, supplied={supplied!r}")


def write_comparison_reports(output, summary, rows):
    from diagnose_diffusion_endpoint import write_csv
    from correction_validation_statistics import validation_reports
    compact = []
    for row in summary:
        compact.append({
            "Condition": row["condition"], "Output": LABELS[row["output"]],
            **{metric: row["full_" + metric] for metric in METRICS},
            **{key: row[key] for key in ("SAM_HIGH", "SAM_LOW") if key in row},
            "E_H": row["E_H"], "E_M": row["E_M"],
            "ROI_PSNR": row["PSNR"], "ROI_SAM": row["SAM"], "ROI_ERGAS": row["ERGAS"],
            "Patches": row["patches"], "Cases_per_patch": row["cases_per_patch"], "HPGC": False,
        })
    write_csv(output / "comparison.csv", compact)
    paired = []
    indexed = {(r["condition"], r["sample"], r["case"], r["output"]): r for r in rows}
    for condition, sample, case in dict.fromkeys((r["condition"], r["sample"], r["case"]) for r in rows):
        corrected = indexed[condition, sample, case, "corrected_x0"]
        for reference in ("state_x0", "last_prediction"):
            old = indexed[condition, sample, case, reference]
            paired.append({"condition": condition, "sample": sample, "case": case, "reference": reference,
                "PSNR_gain_dB": corrected["full_PSNR"] - old["full_PSNR"],
                "SAM_reduction_deg": old["full_SAM"] - corrected["full_SAM"],
                "ERGAS_reduction": old["full_ERGAS"] - corrected["full_ERGAS"],
                "E_H_change": corrected["E_H"] - old["E_H"],
                "E_M_change": corrected["E_M"] - old["E_M"]})
    write_csv(output / "paired_changes.csv", paired)
    for filename, report in validation_reports(rows).items():
        write_csv(output / filename, report)
    print("\n=== DIFFUSION OUTPUT COMPARISON (NO HPGC) ===", flush=True)
    for row in compact:
        print(f"{row['Condition']:<10} {row['Output']:<24} PSNR={row['PSNR']:.6f} "
              f"SAM={row['SAM']:.6f} ERGAS={row['ERGAS']:.6f} E_H={row['E_H']:.7f} E_M={row['E_M']:.7f}", flush=True)
    print("COMPARISON_CSV", (output / "comparison.csv").resolve(), flush=True)


def main(argv=None):
    import diagnose_diffusion_endpoint as endpoint
    endpoint.main(args=parse_args(argv))


if __name__ == "__main__":
    main()
