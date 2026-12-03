"""Actual two-refiner inference and shared-trajectory Warp off/on reports."""
import copy
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import ablate_warp_hpgc as entry
import diagnose_diffusion_endpoint as endpoint
import train_innovation3_gigi_cdrdi as pipeline
from cdrdi_geometry import spectral_project
from innovation1 import terminal_residual_correction


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def records_for(args):
    common = dict(geometry_checkpoint=args.geometry_checkpoint, diffusion_checkpoint=args.diffusion_checkpoint,
                  geometry_steps=args.geometry_steps, refine_hidden=args.refine_hidden, heads=args.heads)
    return {'geometry': {'sha256': 'g'}, 'diffusion': {'extra': {}},
            'state_refiner': {'extra': {**common, 'diffusion_output': 'state'}},
            'terminal_refiner': {'extra': {**common, 'diffusion_output': 'terminal_correction'}}}


def test_cli_and_strict_two_mode_checkpoint_roles():
    args = entry.parse_args([])
    assert args.conditions == ['warp'] and args.cases == 10 and args.max_samples == 0
    assert args.terminal_refiner_checkpoint.endswith('_terminal_correction.pth')
    assert not args.state_refiner_checkpoint.endswith('_terminal_correction.pth')
    records = records_for(args)
    # Old state checkpoints may lack the output-mode field.
    del records['state_refiner']['extra']['diffusion_output']
    entry.validate_refiner_records(args, records)
    records['state_refiner']['extra']['diffusion_output'] = 'terminal_correction'
    with pytest.raises(ValueError, match='state_refiner diffusion_output'):
        entry.validate_refiner_records(args, records)
    records = records_for(args)
    del records['state_refiner']['extra']['geometry_checkpoint']
    with pytest.raises(ValueError, match='mixed-training'):
        entry.validate_refiner_records(args, records)
    records = records_for(args)
    records['terminal_refiner']['extra']['diffusion_checkpoint'] = 'a_different_predictor.pth'
    with pytest.raises(ValueError, match='another diffusion_checkpoint'):
        entry.validate_refiner_records(args, records)
    with pytest.raises(ValueError, match='Warp only'):
        entry.parse_args(['--conditions', 'registered'])
    with pytest.raises(ValueError, match='separately'):
        entry.parse_args(['--refiner_checkpoint', 'ambiguous.pth'])


def test_dry_run_has_no_torch_or_checkpoint_dependency():
    code = "import sys; import ablate_warp_hpgc as a; a.main(['--dry_run']); assert 'torch' not in sys.modules"
    run = subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).resolve().parents[1],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_actual_four_arm_runner_mode_loading_residuals_and_exports(tmp_path, monkeypatch):
    cli = ['--device', 'cpu', '--cases', '2', '--geometry_steps', '1', '--diffusion_steps', '4',
           '--geometry_base_channels', '8', '--diffusion_base_channels', '8', '--time_dim', '32',
           '--spectral_hidden', '2', '--refine_hidden', '8', '--heads', '1',
           '--geometry_checkpoint', str(tmp_path/'geometry.pth'),
           '--diffusion_checkpoint', str(tmp_path/'diffusion.pth'),
           '--state_refiner_checkpoint', str(tmp_path/'state.pth'),
           '--terminal_refiner_checkpoint', str(tmp_path/'terminal.pth'),
           '--output_dir', str(tmp_path/'results')]
    args = entry.parse_args(cli)
    device = torch.device('cpu')
    info = {'n_bands': 31, 'n_msi_bands': 2, 'srf_weights': np.full((2, 31), 1/31), 'protocol': 'synthetic fixture'}
    geo, diff = pipeline._build_frozen_models(args, info, device, load_weights=False)
    for role, model in (('geometry', geo), ('diffusion', diff)):
        torch.save({'model': model.state_dict(), 'extra': {'dataset': 'PaviaU'}}, getattr(args, role+'_checkpoint'))
    for mode, path in (('state', args.state_refiner_checkpoint), ('terminal_correction', args.terminal_refiner_checkpoint)):
        model_args = copy.copy(args)
        model_args.diffusion_output = mode
        refiner = pipeline._build_refiner(model_args, info, device)
        torch.save({'variant': 'full', 'model': refiner.state_dict(), 'epoch': 2, 'extra': vars(model_args)}, path)
    gt = torch.rand(1, 31, 128, 128, generator=torch.Generator().manual_seed(31))
    srf = torch.tensor(info['srf_weights'], dtype=torch.float32)
    dataset = [{'gt': gt[0], 'hr_msi': spectral_project(gt, srf)[0]}]
    loader = type('Loader', (), {'dataset': dataset})()
    monkeypatch.setattr(pipeline, 'build_loaders', lambda cfg: (None, loader, info))
    real_build = pipeline._build_frozen_models
    calls = []

    def tracked_build(*a, **kw):
        geometry, diffusion = real_build(*a, **kw)
        diffusion.register_forward_hook(lambda module, inputs, output: calls.append(1))
        return geometry, diffusion

    monkeypatch.setattr(pipeline, '_build_frozen_models', tracked_build)
    real_residual = pipeline._physical_residual
    residual_inputs = []

    def tracked_residual(process, projector, observed, base):
        residual_inputs.append(base.detach().clone())
        return real_residual(process, projector, observed, base)

    monkeypatch.setattr(pipeline, '_physical_residual', tracked_residual)
    entry.main(cli)
    assert len(calls) == args.cases * args.diffusion_steps
    assert len(residual_inputs) == 2 * args.cases
    output = Path(args.output_dir)
    manifest = json.loads((output/'manifest.json').read_text())
    assert manifest['complete'] and len(manifest['summary']) == 4
    assert set(manifest['checkpoints']) == {'geometry', 'diffusion', 'state_refiner', 'terminal_refiner'}
    with (output/'comparison.csv').open() as f:
        compact = list(csv.DictReader(f))
    assert len(compact) == 4
    assert {(r['Diffusion_output'], r['HPGC']) for r in compact} == {
        ('state', 'off'), ('state', 'on'), ('terminal_correction', 'off'), ('terminal_correction', 'on')}
    with (output/'per_sample.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 * args.cases
    for index in range(0, len(rows), 4):
        group = rows[index:index+4]
        for key in ('observed_sha256', 'gt_sha256', 'msi_sha256', 'HR_valid_pixels', 'LR_valid_pixels'):
            assert len({r[key] for r in group}) == 1
    base = pipeline.build_progressive_process(pipeline._config(args))
    traces = json.loads((output/'traces.json').read_text())
    for index, trace in enumerate(traces):
        with np.load(output/trace['archive']) as saved:
            process = pipeline._process_from_estimate(base, torch.tensor(saved['estimated_rigid']), torch.tensor(saved['estimated_local']))
            corrected, _ = terminal_residual_correction(torch.tensor(saved['state_x0']), torch.tensor(saved['last_prediction']),
                                                       torch.tensor(saved['terminal_state']), process)
            np.testing.assert_array_equal(saved['state_without_hpgc'], saved['state_x0'])
            np.testing.assert_array_equal(saved['terminal_correction_without_hpgc'], corrected.numpy())
            np.testing.assert_array_equal(residual_inputs[2*index].numpy(), saved['state_without_hpgc'])
            np.testing.assert_array_equal(residual_inputs[2*index+1].numpy(), saved['terminal_correction_without_hpgc'])
            assert all(np.isfinite(saved[name]).all() for name in entry.OUTPUTS)
    with (output/'hpgc_gains.csv').open() as f:
        assert len(list(csv.DictReader(f))) == 2
    # Existing results cannot be silently replaced.
    with pytest.raises(FileExistsError):
        entry.main(cli)
