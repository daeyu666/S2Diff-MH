"""Checkpoint provenance and matched training-budget checks for Table X."""
import hashlib
from pathlib import Path


PROTOCOL = "tablex-explicit-adaptation-v1"
MATCHED_KEYS = (
    "dataset", "seed", "patch_size", "stride", "test_size", "scale_ratio", "srf_interp",
    "diffusion_steps", "mtf_nyquist", "psf_truncate", "max_translation", "max_rotation_deg",
    "max_local_px", "control_grid", "min_jacobian", "identity_probability", "min_strength",
    "geometry_steps", "geometry_base_channels", "base_channels", "time_dim", "spectral_hidden",
    "dropout", "epochs", "batch_size", "num_workers", "lr", "weight_decay", "grad_clip",
    "lambda_l1", "lambda_sam", "boundary_probability", "boundary_radius", "eval_cases", "eval_interval",
)
INVERSE_KEYS = ("inverse_iterations", "inverse_tolerance", "inverse_valid_margin_lr", "inverse_residual_tolerance")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reference_settings(record):
    extra = record.get("extra", {})
    missing = [k for k in MATCHED_KEYS + ("init_checkpoint", "geometry_checkpoint") if k not in extra]
    if missing:
        raise ValueError("Reference Stage-2D checkpoint lacks training metadata: " + ", ".join(missing))
    if extra["dataset"] != "PaviaU":
        raise ValueError("This Table X control expects a PaviaU Stage-2D reference")
    if extra.get("acquisition_strategy", "deformation_aware") != "deformation_aware":
        raise ValueError("Reference must be the deformation-aware Stage-2D checkpoint")
    return {k: extra[k] for k in MATCHED_KEYS + ("init_checkpoint", "geometry_checkpoint")}


def validate_adapted_record(record, reference, *, reference_sha256, geometry_sha256, args):
    extra = record.get("extra", {})
    if extra.get("tablex_protocol") != PROTOCOL or extra.get("acquisition_strategy") != "explicit_registration":
        raise ValueError("Expected an independently trained Table X explicit-registration predictor")
    if extra.get("reference_checkpoint_sha256") != reference_sha256:
        raise ValueError("Explicit adaptation was matched to a different Stage-2D reference checkpoint")
    if extra.get("geometry_checkpoint_sha256") != geometry_sha256:
        raise ValueError("Explicit adaptation used different CDRDI weights")
    settings = reference_settings(reference)
    for key in MATCHED_KEYS:
        if extra.get(key) != settings[key]:
            raise ValueError(f"Unmatched training setting: {key}={extra.get(key)!r}, reference={settings[key]!r}")
    for key in INVERSE_KEYS:
        if extra.get(key) != getattr(args, key):
            raise ValueError(f"Explicit train/test inverse registration mismatch: {key}")
    for eval_key, train_key in (("dataset", "dataset"), ("seed", "seed"), ("patch_size", "patch_size"),
                                ("stride", "stride"), ("test_size", "test_size"), ("srf_interp", "srf_interp"),
                                ("scale_ratio", "scale_ratio"), ("geometry_steps", "geometry_steps"),
                                ("geometry_base_channels", "geometry_base_channels"),
                                ("diffusion_base_channels", "base_channels"), ("time_dim", "time_dim"),
                                ("spectral_hidden", "spectral_hidden"), ("dropout", "dropout"),
                                ("diffusion_steps", "diffusion_steps"), ("mtf_nyquist", "mtf_nyquist"),
                                ("psf_truncate", "psf_truncate"), ("max_translation", "max_translation"),
                                ("max_rotation_deg", "max_rotation_deg"), ("max_local_px", "max_local_px"),
                                ("control_grid", "control_grid"), ("min_jacobian", "min_jacobian")):
        if getattr(args, eval_key) != settings[train_key]:
            raise ValueError(f"Evaluation/reference mismatch: {eval_key}")
    ref_selection_mode = reference.get("extra", {}).get("diffusion_output", "state")
    if extra.get("diffusion_output") != ref_selection_mode:
        raise ValueError("Explicit and reference checkpoint selection used different validation output modes")

