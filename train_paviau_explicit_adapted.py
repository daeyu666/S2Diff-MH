"""Train the Table X explicit-registration control using the Stage-2D budget.

Only the acquisition path changes. Geometry during training remains estimated,
matching Stage-2D; Oracle is supplied during paired final evaluation only.
"""
import argparse
import json
from pathlib import Path

import torch

import train_cdrdi_diffusion_estimated as trainer
from tablex_protocol import PROTOCOL, reference_settings, sha256_file


def read_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def prepare_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference_checkpoint", required=True,
                   help="The actual deformation-aware Stage-2D predictor used in Table X.")
    p.add_argument("--init_checkpoint", default="", help="Relocated copy of the SAME initialization recorded by Stage-2D.")
    p.add_argument("--geometry_checkpoint", default="", help="Relocated copy of the SAME CDRDI checkpoint.")
    p.add_argument("--data_root", default="./data/raw")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--checkpoint_root", default="./checkpoints/tablex_explicit_adapted")
    p.add_argument("--log_root", default="./logs/tablex_explicit_adapted")
    p.add_argument("--save_name", default="PaviaU_explicit_adapted")
    p.add_argument("--dry_run", action="store_true")
    cli = p.parse_args(argv)
    reference = read_checkpoint(cli.reference_checkpoint)
    settings = reference_settings(reference)
    extra = reference["extra"]
    selection_mode = extra.get("diffusion_output", "state")
    args = trainer.parse_args([], defaults={**settings, "diffusion_output": selection_mode})
    for key in ("data_root", "device", "checkpoint_root", "log_root", "save_name"):
        setattr(args, key, getattr(cli, key))
    args.acquisition_strategy = "explicit_registration"
    args.tablex_protocol = PROTOCOL
    args.reference_checkpoint = str(Path(cli.reference_checkpoint).resolve())
    args.reference_checkpoint_sha256 = sha256_file(cli.reference_checkpoint)
    args.reference_selected_epoch = reference.get("epoch")
    args.training_geometry = "estimated"
    args.validation_selection = "estimated_explicit_full_PSNR"
    for key in ("init_checkpoint", "geometry_checkpoint"):
        original = str(settings[key])
        relocated = getattr(cli, key) or original
        if Path(relocated).name != Path(original).name:
            raise ValueError(f"--{key} must be a copy of the recorded file {original}; got {relocated}")
        if not Path(relocated).is_file():
            raise FileNotFoundError(f"Missing shared {key}: {relocated}. Supply --{key} with its relocated path.")
        actual_hash = sha256_file(relocated)
        recorded_hash = extra.get(key + "_sha256")
        if recorded_hash and recorded_hash != actual_hash:
            raise ValueError(f"Shared {key} hash differs from the reference training record")
        setattr(args, key, str(Path(relocated).resolve()))
        setattr(args, key + "_sha256", actual_hash)
        setattr(args, key + "_reference_hash_verified", bool(recorded_hash))
    if args.epochs < 1 or args.eval_interval < 1:
        raise ValueError("Reference training budget must be positive")
    for suffix in (".pth", "_last.pth"):
        path = Path(args.checkpoint_root) / (args.save_name + suffix)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}; choose a different --save_name")
    return cli, args


def main(argv=None):
    cli, args = prepare_args(argv)
    print(json.dumps(vars(args), ensure_ascii=False, indent=2))
    print("Matched Stage-2D maximum budget; training geometry=estimated; Oracle is evaluation-only.")
    print("Validation output mode inherited:", args.diffusion_output)
    if not args.init_checkpoint_reference_hash_verified:
        print("NOTE: old reference has no initialization hash; filename is checked, but identical original bytes require your unchanged archived initialization.")
    if cli.dry_run:
        print("DRY_RUN_OK: metadata/files checked; no data, models or training loaded.")
        return
    trainer.main(args)


if __name__ == "__main__":
    main()
