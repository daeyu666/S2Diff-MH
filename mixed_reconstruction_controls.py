"""Mixed controls: shared frozen CDRDI, shared physical boundary, no HPGC.

Generic interior uses only Gaussian/bicubic/bilinear states transported by the
same estimated warp and its normalized adjoint. It never substitutes generic
LR observations for the measured physical acquisition.
"""
import csv
import hashlib
import random
from pathlib import Path

import torch
import torch.nn.functional as F

import reconstruction_controls as controls
from degradations.deformation_aware import DeformationAwareProgressiveDegradation
from losses import SAMLoss
from metrics import MetricAverager, calc_metrics
from models.cdrdi_residual_solver import LearnedPhysicalResidualSolver
from train_cdrdi_diffusion_estimated import _estimate_geometry
from train_cdrdi_diffusion_oracle import sample_training_geometry


PROTOCOL = "mixed-estimated-geometry-reconstruction-controls-v1"
MIXED_KEYS = ("geometry_steps", "geometry_base_channels", "max_translation", "max_rotation_deg",
              "max_local_px", "control_grid", "min_jacobian", "identity_probability", "min_strength", "eval_cases")


def make_generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


class GeometryGenericTrajectory:
    """Normalize W* G_t(W z) using the SAME estimated W as physical diffusion.

    This is ordinary geometric transport, not PSF calibration, pixel-area
    integration or a physical sensor adjoint. G_t is blur/bicubic/bilinear.
    MatchedObservationProcess replaces t=T by the common physical boundary.
    """
    def __init__(self, generic, geometry):
        self.generic, self.geometry = generic, geometry
        self.total_steps, self.stages, self.operator = generic.total_steps, generic.stages, generic.operator
        self.normalizers = {}

    def _validate_t(self, t):
        return self.generic._validate_t(t)

    def transition_timesteps(self, radius=1):
        return self.generic.transition_timesteps(radius=radius)

    def _raw(self, x, t):
        return self.geometry._warp_adjoint(self.generic.state_at(self.geometry._warp(x), t))

    def state_at(self, x, t):
        t = self._validate_t(t)
        if t == 0:
            return x
        key = (t, x.shape[0], *x.shape[-2:], str(x.device), str(x.dtype))
        if key not in self.normalizers:
            ones = x.new_ones((x.shape[0], 1, *x.shape[-2:]))
            self.normalizers[key] = self._raw(ones, t).clamp_min(1e-8).detach()
        return self._raw(x, t) / self.normalizers[key]


class MixedControlContext:
    is_mixed = True

    def __init__(self, cfg, info, device):
        self.cfg, self.device = cfg, torch.device(device)
        self.template = controls.build_process(cfg)
        self.physical = self.template.observation_process
        self.srf = torch.as_tensor(info["srf_weights"], dtype=torch.float32, device=device)
        # Loading a frozen front end must not change common predictor initialization.
        with torch.random.fork_rng(devices=[]):
            self.geometry_model = LearnedPhysicalResidualSolver(
                info["n_msi_bands"], base_channels=cfg.geometry_base_channels,
                control_grid=cfg.control_grid, max_translation=cfg.max_translation,
                max_rotation_deg=cfg.max_rotation_deg, max_local_px=cfg.max_local_px).to(device)
        from utils import load_checkpoint
        try:
            record = torch.load(cfg.geometry_checkpoint, map_location="cpu", weights_only=False)
        except TypeError:
            record = torch.load(cfg.geometry_checkpoint, map_location="cpu")
        if record.get("extra", {}).get("dataset") not in (None, cfg.dataset):
            raise ValueError("Frozen geometry checkpoint belongs to another dataset")
        load_checkpoint(self.geometry_model, cfg.geometry_checkpoint, map_location=str(device), load_optimizer=False)
        self.geometry_model.eval().requires_grad_(False)

    def from_geometry(self, rigid, local):
        physical = DeformationAwareProgressiveDegradation(self.physical, rigid=rigid, local_field=local)
        trajectory = (GeometryGenericTrajectory(self.template.trajectory, physical)
                      if self.cfg.experiment == "generic_cold" else physical)
        return controls.MatchedObservationProcess(physical, trajectory)

    @torch.no_grad()
    def from_observation(self, observed, msi):
        rigid, local = _estimate_geometry(self.geometry_model, y_h=observed, hr_msi=msi,
            p0=self.physical.operator, srf=self.srf, steps=self.cfg.geometry_steps)
        return self.from_geometry(rigid, local)

    @torch.no_grad()
    def synthesize(self, gt, generator, *, training):
        from cdrdi_geometry import sample_synthetic_geometry
        b, _, h, w = gt.shape
        if training:
            phi = sample_training_geometry(b, h, w, device=gt.device, dtype=gt.dtype,
                generator=generator, args=self.cfg)
        else:
            if b != 1:
                raise ValueError("Validation synthesis requires one patch at a time")
            phi = sample_synthetic_geometry(h, w, device=gt.device, dtype=gt.dtype,
                generator=generator, max_translation=self.cfg.max_translation,
                max_rotation_deg=self.cfg.max_rotation_deg, max_local_px=self.cfg.max_local_px,
                control_grid=self.cfg.control_grid, min_jacobian=self.cfg.min_jacobian)
        rigid = torch.stack((phi.dx, phi.dy, phi.theta_deg), dim=1)
        truth = DeformationAwareProgressiveDegradation(self.physical, rigid=rigid, local_field=phi.local_field)
        return truth.terminal_observation(gt)

    @torch.no_grad()
    def predict(self, model, observed, msi):
        return controls.predict(model, self.from_observation(observed, msi), observed, msi, self.cfg)

    @torch.no_grad()
    def predict_registered(self, model, observed, msi):
        return controls.predict(model, self.template, observed, msi, self.cfg)


def train_one_epoch(model, loader, optimizer, context, cfg, device, *, epoch):
    model.train()
    context.geometry_model.eval()
    sam_fn = SAMLoss()
    rng = random.Random(cfg.seed + epoch * 1000003 + 7919)
    geometry_rng = make_generator(device, cfg.seed + epoch * 1000003 + 93000)
    sums = dict(loss=0., l1=0., sam=0., deg=0.)
    samples = updates = 0
    for batch in loader:
        gt, msi = (batch[key].to(device, non_blocking=True) for key in ("gt", "hr_msi"))
        with torch.no_grad():
            observed = context.synthesize(gt, geometry_rng, training=True)
            process = context.from_observation(observed, msi)
        pred, _ = controls.training_prediction(model, process, gt, msi, cfg, rng, observed_lr=observed)
        l1, sam = F.l1_loss(pred, gt), sam_fn(pred, gt)
        deg = F.l1_loss(process.terminal_observation(pred), observed) if cfg.lambda_deg else pred.new_zeros(())
        loss = cfg.lambda_l1 * l1 + cfg.lambda_sam * sam + cfg.lambda_deg * deg
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite mixed reconstruction-control loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip or float("inf"), error_if_nonfinite=True)
        optimizer.step()
        for key, value in zip(sums, (loss, l1, sam, deg)):
            sums[key] += float(value.detach()) * gt.shape[0]
        samples += gt.shape[0]
        updates += 1
    if not samples:
        raise ValueError("Empty mixed training loader")
    return {**{key: value / samples for key, value in sums.items()}, "samples": samples, "updates": updates}


@torch.no_grad()
def evaluate(model, loader, context, cfg, device):
    """Select checkpoints by held-out Warp PSNR; never evaluate the test split."""
    model.eval()
    warp, registered, initial = MetricAverager(), MetricAverager(), MetricAverager()
    digest = hashlib.sha256()
    patches = 0
    for batch in loader:
        for index in range(batch["gt"].shape[0]):
            gt = batch["gt"][index:index+1].to(device)
            msi = batch["hr_msi"][index:index+1].to(device)
            reg_lr = context.physical.terminal_observation(gt)
            registered.update(calc_metrics(context.predict_registered(model, reg_lr, msi), gt, cfg.scale_ratio))
            generator = make_generator(device, cfg.seed + 94000)
            for _ in range(cfg.eval_cases):
                observed = context.synthesize(gt, generator, training=False)
                process = context.from_observation(observed, msi)
                prediction = controls.predict(model, process, observed, msi, cfg)
                warp.update(calc_metrics(prediction, gt, cfg.scale_ratio))
                initial.update(calc_metrics(process.terminal_state(observed, target_size=tuple(gt.shape[-2:])), gt, cfg.scale_ratio))
                for tensor in (gt, observed, msi):
                    digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
            patches += 1
    if not patches:
        raise ValueError("Empty mixed validation loader")
    return {**warp.average(), **{"registered_"+k: v for k, v in registered.average().items()},
            "INIT_PSNR": initial.average()["PSNR"], "INIT_SAM": initial.average()["SAM"],
            "test_patches": patches, "warp_observations": patches * cfg.eval_cases,
            "input_sha256": digest.hexdigest(), "selection_condition": "warp"}


@torch.no_grad()
def test_multiseed(cfg, loader, info, device, model, state, signature, paths, checkpoint):
    from multiseed_deformation_protocol import run_multiseed_suite, file_sha256
    context = MixedControlContext(cfg, info, device)
    output = Path(cfg.output_dir) if cfg.output_dir else paths["output"] / "main_table"
    metadata = {"method": cfg.experiment, "dataset": cfg.dataset, "training_stage": "mixed",
        "no_HPGC": True, "control_protocol": signature, "checkpoint_epoch": state["epoch"],
        "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": file_sha256(checkpoint),
        "geometry_checkpoint_sha256": file_sha256(cfg.geometry_checkpoint),
        "params": sum(p.numel() for p in model.parameters()),
        "predictor_calls": 1 if cfg.experiment == "single_step" else cfg.diffusion_steps}
    report = run_multiseed_suite(loader.dataset, lambda y, m: context.predict(model, y, m),
        context.physical.operator.degrade, predict_registered=lambda y, m: context.predict_registered(model, y, m),
        device=device, output_dir=output, metadata=metadata, geometry_seeds=cfg.geometry_seeds,
        cases=cfg.cases, eval_seed=cfg.eval_seed, control_grid=cfg.control_grid, min_jacobian=cfg.min_jacobian,
        max_translation=cfg.max_translation, max_rotation_deg=cfg.max_rotation_deg, max_local_px=cfg.max_local_px,
        scale_ratio=cfg.scale_ratio, max_samples=cfg.max_samples, resume_output=cfg.resume_output,
        overwrite_output=cfg.overwrite_output)
    row = {"dataset": cfg.dataset, "experiment": cfg.experiment, "condition": "mixed",
        "diffusion_output": "direct" if cfg.experiment == "single_step" else cfg.diffusion_output,
        "seed": cfg.seed, "epoch": state["epoch"], "training_updates": state["updates"],
        "params": metadata["params"], "predictor_calls": metadata["predictor_calls"],
        "test_patches": report["test_conditions"]["test_patch_count"],
        "warp_observations": report["test_conditions"]["warp_observations"],
        "geometry_seeds": ",".join(map(str, cfg.geometry_seeds)), "cases_per_seed": cfg.cases,
        **{"Registered_"+k: v for k, v in report["Registered"].items()},
        **{"Warp_"+k+"_mean": v for k, v in report["Warp"]["mean"].items()},
        **{"Warp_"+k+"_std": v for k, v in report["Warp"]["std"].items()},
        "checkpoint_sha256": metadata["checkpoint_sha256"], "details_dir": str(output.resolve())}
    summary = Path(cfg.output_root) / "mixed_reconstruction_controls" / "summary.csv"
    existing = {}
    key = lambda r: (str(r["dataset"]), str(r["experiment"]), str(r["diffusion_output"]), str(r["seed"]))
    if summary.is_file():
        with summary.open(newline="", encoding="utf-8-sig") as handle:
            existing = {key(r): r for r in csv.DictReader(handle)}
    existing[key(row)] = row
    summary.parent.mkdir(parents=True, exist_ok=True)
    temporary = summary.with_suffix(".tmp.csv")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(existing[k] for k in sorted(existing))
    temporary.replace(summary)
    print("MIXED_CONTROLS_SUMMARY", summary.resolve(), flush=True)
    return row
