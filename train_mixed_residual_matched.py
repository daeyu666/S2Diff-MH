"""Adapt a registered matched Residual refiner using the mixed Full budget.

PaviaU / terminal_correction only. Frozen CDRDI and diffusion are unchanged.
Training is delegated to the existing mixed-refiner implementation.
"""
import argparse
import json
from pathlib import Path


TRAIN_FIELDS = (
    "dataset", "seed", "patch_size", "stride", "test_size", "scale_ratio", "srf_interp",
    "diffusion_steps", "mtf_nyquist", "psf_truncate", "max_translation", "max_rotation_deg",
    "max_local_px", "control_grid", "min_jacobian", "identity_probability", "min_strength",
    "geometry_steps", "geometry_base_channels", "diffusion_base_channels", "time_dim", "spectral_hidden",
    "dropout", "refine_hidden", "heads", "epochs", "batch_size", "num_workers", "lr", "weight_decay",
    "grad_clip", "lambda_l1", "lambda_ang", "lambda_phy", "lambda_msi", "eval_cases", "eval_interval",
    "save_interval", "region_fraction", "monitor",
)


def read_record(path):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def prepare(argv=None):
    import train_innovation3_gigi_cdrdi as trainer
    from tablex_protocol import sha256_file
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference_checkpoint", default="./checkpoints/innovation3_gigi_cdrdi/PaviaU_innovation3_gigi_cdrdi_full_k9_150ep_terminal_correction.pth")
    p.add_argument("--init_refiner_checkpoint", default="", help="Registered Residual checkpoint, never the Full HPGC weights")
    p.add_argument("--geometry_checkpoint", default="")
    p.add_argument("--diffusion_checkpoint", default="")
    p.add_argument("--data_root", default="./data/raw")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--checkpoint_root", default="./checkpoints/innovation3_gigi_cdrdi")
    p.add_argument("--log_root", default="./logs/mixed_residual_matched")
    p.add_argument("--save_name", default="")
    p.add_argument("--dry_run", action="store_true")
    cli = p.parse_args(argv)
    record = read_record(cli.reference_checkpoint)
    extra = record.get("extra", {})
    if record.get("variant", extra.get("variant")) != "full" or extra.get("dataset") != "PaviaU":
        raise ValueError("Reference must be a PaviaU mixed Full HPGC checkpoint")
    if extra.get("diffusion_output", "state") != "terminal_correction":
        raise ValueError("Reference must use terminal_correction")
    missing = [key for key in TRAIN_FIELDS + ("geometry_checkpoint", "diffusion_checkpoint") if key not in extra]
    if missing:
        raise ValueError("Reference lacks matched training configuration: " + ", ".join(missing))
    args = trainer.build_arg_parser().parse_args([])
    for key in TRAIN_FIELDS:
        setattr(args, key, extra[key])
    args.disable_tangent = extra.get("disable_tangent", False)
    args.stage, args.variant, args.diffusion_output = "train", "residual", "terminal_correction"
    args.resume, args.overwrite_run = "", False
    args.from_scratch = bool(extra.get("from_scratch", False))
    for key in ("data_root", "device", "checkpoint_root", "log_root"):
        setattr(args, key, getattr(cli, key))
    args.save_name = cli.save_name or f"PaviaU_innovation3_gigi_cdrdi_residual_matched_k{args.geometry_steps}_{args.epochs}ep"
    args.matched_full_checkpoint = str(Path(cli.reference_checkpoint).resolve())
    args.matched_full_checkpoint_sha256 = sha256_file(cli.reference_checkpoint)
    args.matched_full_selected_epoch = record.get("epoch")
    for key in ("geometry_checkpoint", "diffusion_checkpoint"):
        source = getattr(cli, key) or extra[key]
        if Path(source).name != Path(extra[key]).name:
            raise ValueError(f"Shared {key} must match the Full training record: {extra[key]}")
        if not Path(source).is_file():
            raise FileNotFoundError(f"Missing {key}: {source}; supply its relocated path")
        digest = sha256_file(source)
        if extra.get(key + "_sha256") and extra[key + "_sha256"] != digest:
            raise ValueError(f"Shared {key} hash differs from Full training")
        setattr(args, key, str(Path(source).resolve()))
        setattr(args, key + "_sha256", digest)
    args.initialization_audit = {"full_registered_checkpoint": extra.get("init_refiner_checkpoint"),
                                 "registered_pretraining_compared": False, "differences": {}}
    if args.from_scratch:
        if cli.init_refiner_checkpoint:
            raise ValueError("Full was trained from scratch; omit --init_refiner_checkpoint for the matched control")
        args.init_refiner_checkpoint = ""
    else:
        args.init_refiner_checkpoint = cli.init_refiner_checkpoint or "./checkpoints/PaviaU/ablation_hpgc/PaviaU_HPGC_Residual_Matched_terminal_correction.pth"
        init = read_record(args.init_refiner_checkpoint)
        ix = init.get("extra", {})
        if init.get("variant", ix.get("variant")) != "residual":
            raise ValueError("Initialization must be Registered Residual Refiner (matched), not Full HPGC")
        if ix.get("dataset", "PaviaU") != "PaviaU":
            raise ValueError("Residual initializer is not PaviaU")
        if "geometry_checkpoint" in ix or "diffusion_checkpoint" in ix:
            raise ValueError("Use the registered Residual initializer, not a previously mixed-adapted checkpoint")
        for key in ("refine_hidden", "heads", "disable_tangent"):
            if key in ix and ix[key] != getattr(args, key):
                raise ValueError(f"Registered Residual initializer architecture mismatch: {key}")
        args.init_refiner_checkpoint_sha256 = sha256_file(args.init_refiner_checkpoint)
        args.initialization_audit["residual_registered_mode"] = ix.get("diffusion_output", "state")
        full_init = Path(extra.get("init_refiner_checkpoint") or "__missing_initializer__")
        if full_init.is_file():
            fx = read_record(full_init).get("extra", {})
            audit_keys = ("diffusion_output", "epochs", "batch_size", "lr", "lambda_l1", "lambda_ang", "lambda_phy", "lambda_msi")
            differences = {k: {"full": fx.get(k, "state" if k == "diffusion_output" else None),
                               "residual": ix.get(k, "state" if k == "diffusion_output" else None)}
                           for k in audit_keys if fx.get(k, "state" if k == "diffusion_output" else None) != ix.get(k, "state" if k == "diffusion_output" else None)}
            args.initialization_audit.update(registered_pretraining_compared=True,
                full_registered_sha256=sha256_file(full_init), differences=differences)
        args.init_refiner_checkpoint = str(Path(args.init_refiner_checkpoint).resolve())
    if args.epochs < 1 or min(args.eval_interval, args.save_interval) < 1:
        raise ValueError("Reference training budget must be positive")
    return cli, args


def main(argv=None):
    cli, args = prepare(argv)
    print(json.dumps(vars(args), ensure_ascii=False, indent=2), flush=True)
    print("MATCHED_MIXED_BUDGET: Full configuration inherited; only refiner architecture and registered initializer change.")
    if not args.from_scratch and (not args.initialization_audit["registered_pretraining_compared"] or args.initialization_audit["differences"]):
        print("INITIALIZATION_AUDIT: registered pretraining equivalence is unverified or differs; see initialization_audit above. Matched parameter count/mixed budget does not imply identical initialization histories.", flush=True)
    if cli.dry_run:
        return
    import train_innovation3_gigi_cdrdi as trainer
    trainer.train(args)


if __name__ == "__main__":
    main()
