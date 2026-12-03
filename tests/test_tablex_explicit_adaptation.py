import copy
import csv
import json
from types import SimpleNamespace

import pytest
import torch

import run_paviau_cdrdi_registration_ablation as ablation
import train_cdrdi_diffusion_estimated as trainer
import train_paviau_explicit_adapted as control
from config import TrainConfig
from degradations.physical import PhysicalDegradation
from degradations.progressive import ProgressiveDegradation
from explicit_lr_registration import inverse_register_lr
from main import build_model
from models.cdrdi_residual_solver import LearnedPhysicalResidualSolver
from tablex_protocol import MATCHED_KEYS, PROTOCOL, validate_adapted_record


@pytest.fixture(autouse=True)
def small_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def inverse_args():
    return dict(scale_ratio=4, iterations=40, tolerance=1e-4,
                valid_margin_lr=1, residual_tolerance=0.1)


def test_inverse_direction_and_hr_to_lr_units():
    # y(p)=X(p+dx); explicit registration must sample y(q-dx).
    y = torch.arange(12.).view(1, 1, 1, 12).expand(1, 1, 12, 12).clone() + 1
    rigid = torch.tensor([[4., 0., 0.]])  # 4 HR pixels = 1 LR pixel
    result, valid, diagnostics = inverse_register_lr(y, rigid, torch.zeros(1, 2, 48, 48), **inverse_args())
    target = y - 1
    assert torch.allclose(result[valid], target[valid], atol=1e-5)
    assert diagnostics['inverse_residual_p95_lr_px'] < 1e-5


def test_explicit_trajectory_is_anchored_to_resampled_observation():
    torch.manual_seed(19)
    gt = torch.rand(2, 3, 32, 32)
    observed = torch.rand(2, 3, 8, 8)  # deliberately not a clean aligned acquisition
    base = ProgressiveDegradation(PhysicalDegradation(scale_ratio=4), total_steps=12)
    args = trainer.parse_args(['--acquisition_strategy', 'explicit_registration'])
    rigid = torch.tensor([[2., -1., 0.], [-1., 1., 0.]])
    process, registered = trainer.acquisition_pair(base, object(), observed, rigid, torch.zeros(2, 2, 32, 32), args)
    assert process is base
    t = torch.tensor([3, 12])
    anchored = trainer.observation_anchored_batch_state(process, gt, registered, t)
    q = base.terminal_state(registered, target_size=(32, 32))
    assert torch.allclose(anchored[1], q[1], atol=1e-5)
    assert torch.allclose(anchored[0], (base.state_at(gt, 3) + q - base.state_at(gt, 12))[0], atol=1e-5)
    assert not torch.allclose(q, base.state_at(gt, 12))
    default_args = trainer.parse_args([])
    deform = object()
    p, original = trainer.acquisition_pair(base, deform, observed, rigid, torch.zeros(2, 2, 32, 32), default_args)
    assert p is deform and original is observed


@pytest.fixture
def records(tmp_path):
    args = trainer.parse_args([])
    args.base_channels, args.geometry_base_channels = 8, 8
    args.time_dim, args.spectral_hidden = 16, 2
    args.epochs, args.eval_interval, args.eval_cases = 1, 1, 1
    args.batch_size, args.geometry_steps = 1, 1
    args.patch_size, args.test_size = 64, 64
    args.identity_probability = 0.0
    args.init_checkpoint = str(tmp_path / 'shared_init.pth')
    args.geometry_checkpoint = str(tmp_path / 'geometry.pth')
    info = {'n_bands': 6, 'n_msi_bands': 2, 'srf_weights': torch.full((2, 6), 1/6).numpy()}
    cfg = TrainConfig(predictor='raw_direct', base_channels=8, time_dim=16, spectral_hidden=2)
    model = build_model(cfg, info, torch.device('cpu'))
    torch.save({'model': model.state_dict()}, args.init_checkpoint)
    geometry = LearnedPhysicalResidualSolver(2, base_channels=8, control_grid=5)
    torch.save({'model': geometry.state_dict(), 'extra': {'dataset': 'PaviaU', 'variant': 'recursive', 'steps': 6}}, args.geometry_checkpoint)
    reference = tmp_path / 'reference.pth'
    torch.save({'model': model.state_dict(), 'epoch': 1, 'extra': vars(args)}, reference)
    cli = ['--reference_checkpoint', str(reference), '--device', 'cpu',
           '--checkpoint_root', str(tmp_path / 'out'), '--log_root', str(tmp_path / 'logs')]
    return args, info, reference, cli


def test_inherits_budget_and_requires_same_initialization(records):
    original, info, reference, cli = records
    _, args = control.prepare_args(cli)
    assert all(getattr(args, k) == getattr(original, k) for k in MATCHED_KEYS)
    assert args.diffusion_output == 'state'
    assert args.acquisition_strategy == 'explicit_registration'
    assert args.training_geometry == 'estimated'
    with pytest.raises(ValueError, match='recorded file'):
        control.prepare_args(cli + ['--init_checkpoint', str(reference)])
    record = torch.load(reference, weights_only=False)
    del record['extra']['epochs']
    torch.save(record, reference)
    with pytest.raises(ValueError, match='epochs'):
        control.prepare_args(cli)


def test_actual_training_and_all_six_paired_arms(records, monkeypatch, tmp_path):
    original, info, reference, cli = records
    _, train_args = control.prepare_args(cli)
    torch.manual_seed(71)
    batch = {'gt': torch.rand(1, 6, 64, 64), 'hr_msi': torch.rand(1, 2, 64, 64)}
    monkeypatch.setattr(trainer, 'build_train_val_test_loaders', lambda cfg: ([batch], [batch], [batch], info))
    # Use actual observation-only CDRDI, acquisition operators, predictor, backward,
    # optimizer, checkpoint selection and serialization on a tiny synthetic fixture.
    trainer.main(train_args)
    adapted_path = tmp_path / 'out' / 'PaviaU_explicit_adapted.pth'
    adapted = torch.load(adapted_path, weights_only=False)
    initial = torch.load(original.init_checkpoint, weights_only=False)
    assert adapted['epoch'] == 1
    assert any(not torch.equal(v, initial['model'][k]) for k, v in adapted['model'].items())
    full = tmp_path / 'registered_full.pth'
    torch.save({'extra': {'dataset': 'PaviaU', 'variant': 'full', 'baseline_checkpoint_type': 'standard',
                         'baseline_checkpoint': original.init_checkpoint,
                         'base_channels': 8, 'time_dim': 16, 'spectral_hidden': 2}}, full)
    args = ablation.parse_args([
        '--geometry_checkpoint', original.geometry_checkpoint, '--diffusion_checkpoint', str(reference),
        '--registered_checkpoint', original.init_checkpoint, '--registered_full_checkpoint', str(full),
        '--explicit_adapted_checkpoint', str(adapted_path), '--geometry_steps', '1',
        '--geometry_base_channels', '8', '--diffusion_base_channels', '8', '--time_dim', '16',
        '--spectral_hidden', '2', '--patch_size', '64', '--test_size', '64', '--cases', '1', '--device', 'cpu',
    ])
    checkpoint_info = ablation._validate_checkpoints(args)
    assert checkpoint_info['explicit_adapted']['extra']['tablex_protocol'] == PROTOCOL
    monkeypatch.setattr(ablation.pipeline, 'build_loaders', lambda cfg: (None, [batch], info))
    actual_reconstruct = ablation.pipeline.reconstruct_from_terminal_lr
    observed_modes = []

    def tracked_reconstruct(*positional, **keywords):
        observed_modes.append(keywords.get('output_mode'))
        return actual_reconstruct(*positional, **keywords)

    monkeypatch.setattr(ablation.pipeline, 'reconstruct_from_terminal_lr', tracked_reconstruct)
    monkeypatch.setattr(ablation.registered_pipeline, 'reconstruct_from_terminal_lr', tracked_reconstruct)
    for mode in ('state', 'terminal_correction'):
        observed_modes.clear()
        args.diffusion_output = mode
        args.output_dir = str(tmp_path / mode)
        ablation.run(args)
        assert observed_modes == [mode] * 6
        with (tmp_path / mode / 'per_case.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 6
        assert len({r['observed_sha256'] for r in rows}) == 1
        assert len({r['valid_hr_fraction'] for r in rows}) == 1
        assert {r['diffusion_output'] for r in rows} == {mode}
        assert any(r['variant'] == 'Oracle + Explicit Registration + Adapted' for r in rows)
        manifest = json.loads((tmp_path / mode / 'manifest.json').read_text())
        assert manifest['diffusion_output'] == mode
        with (tmp_path / mode / 'contrasts.csv').open() as handle:
            contrasts = list(csv.DictReader(handle))
        assert {row['Geometry'] for row in contrasts} == {'Estimated', 'Oracle'}
    # Prevent accidentally loading the existing adapted checkpoint into the new arm.
    with pytest.raises(ValueError, match='independently trained'):
        validate_adapted_record(torch.load(reference, weights_only=False),
                                torch.load(reference, weights_only=False),
                                reference_sha256='bad', geometry_sha256='bad', args=args)
    bad = copy.deepcopy(adapted)
    bad['extra']['epochs'] += 1
    with pytest.raises(ValueError, match='Unmatched training setting: epochs'):
        validate_adapted_record(bad, torch.load(reference, weights_only=False),
                                reference_sha256=adapted['extra']['reference_checkpoint_sha256'],
                                geometry_sha256=adapted['extra']['geometry_checkpoint_sha256'], args=args)
