"""One reverse pass, three diffusion-only endpoints, no HPGC entry paths."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import compare_terminal_outputs as comparison
import diagnose_diffusion_endpoint as endpoint
import train_innovation3_gigi_cdrdi as pipeline
from cdrdi_geometry import spectral_project
from innovation1 import terminal_residual_correction


@pytest.fixture(autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_defaults_and_refiner_rejection():
    args = comparison.parse_args([])
    assert args.compare_terminal_outputs and args.max_samples == 0 and args.cases == 10
    assert args.geometry_checkpoint.endswith('PaviaU_recursive_k6_finalonly_500ep_lr1e4.pth')
    assert args.diffusion_checkpoint.endswith('PaviaU_estimated_deform_diffusion_k9_60ep.pth')
    assert args.conditions == ['registered', 'warp']
    assert args.refiner_checkpoint == ''
    with pytest.raises(ValueError, match='excludes HPGC'):
        comparison.parse_args(['--refiner_checkpoint', 'not_used.pth'])
    code = "import sys; import compare_terminal_outputs as c; c.main(['--dry_run']); assert 'torch' not in sys.modules"
    result = subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).resolve().parents[1], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_checkpoint_geometry_and_architecture_preflight():
    args = comparison.parse_args([])
    records = {'geometry': {'sha256': 'geometry-hash'}, 'diffusion': {'extra': {
        'geometry_checkpoint': args.geometry_checkpoint, 'geometry_steps': 9,
        'base_channels': 64, 'spectral_hidden': 8, 'diffusion_steps': 12}}}
    comparison.validate_comparison_checkpoints(args, records)
    records['diffusion']['extra']['geometry_checkpoint'] = 'PaviaU_recursive_k6_finalonly_300ep_lr1e4.pth'
    with pytest.raises(ValueError, match='different CDRDI'):
        comparison.validate_comparison_checkpoints(args, records)
    records['diffusion']['extra']['geometry_checkpoint'] = args.geometry_checkpoint
    records['diffusion']['extra']['base_channels'] = 128
    with pytest.raises(ValueError, match='base_channels'):
        comparison.validate_comparison_checkpoints(args, records)


def test_real_checkpoints_three_outputs_single_loop_and_no_refiner(tmp_path, monkeypatch):
    args = comparison.parse_args([
        '--device', 'cpu', '--cases', '2', '--diffusion_steps', '4', '--geometry_steps', '1',
        '--geometry_base_channels', '8', '--diffusion_base_channels', '8', '--time_dim', '32',
        '--spectral_hidden', '2', '--output_dir', str(tmp_path / 'results'),
    ])
    info = {'n_bands': 31, 'n_msi_bands': 2, 'srf_weights': np.full((2, 31), 1/31),
            'protocol': 'synthetic checkpoint fixture'}
    device = torch.device('cpu')
    geometry, diffusion = pipeline._build_frozen_models(args, info, device, load_weights=False)
    args.geometry_checkpoint = str(tmp_path / 'geometry500.pth')
    args.diffusion_checkpoint = str(tmp_path / 'diffusion60.pth')
    for role, model in [('geometry', geometry), ('diffusion', diffusion)]:
        extra = {'dataset': 'PaviaU'}
        if role == 'diffusion':
            extra.update(geometry_checkpoint=args.geometry_checkpoint, geometry_steps=1, base_channels=8,
                         diffusion_steps=4, time_dim=32, spectral_hidden=2)
        torch.save({'model': model.state_dict(), 'epoch': 2, 'extra': extra}, getattr(args, role+'_checkpoint'))
    generator = torch.Generator().manual_seed(82)
    gt = torch.rand(1, 31, 128, 128, generator=generator)
    srf = torch.tensor(info['srf_weights'], dtype=torch.float32)
    dataset = [{'gt': gt[0], 'hr_msi': spectral_project(gt, srf)[0]}]
    loader = type('Loader', (), {'dataset': dataset})()
    monkeypatch.setattr(pipeline, 'build_loaders', lambda cfg: (None, loader, info))

    def forbidden(*a, **kw):
        raise AssertionError('HPGC must never be built or loaded')

    monkeypatch.setattr(pipeline, '_build_refiner', forbidden)
    monkeypatch.setattr(pipeline, '_load_training_checkpoint', forbidden)
    real_builder = pipeline._build_frozen_models
    predictor_calls = []

    def tracked_builder(*a, **kw):
        geo, diff = real_builder(*a, **kw)
        diff.register_forward_hook(lambda module, inputs, output: predictor_calls.append(1))
        return geo, diff

    monkeypatch.setattr(pipeline, '_build_frozen_models', tracked_builder)
    endpoint.main(args=args)
    assert len(predictor_calls) == (1 + args.cases) * args.diffusion_steps
    output = Path(args.output_dir)
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['complete']
    assert set(manifest['checkpoints']) == {'geometry', 'diffusion'}
    assert manifest['three_output_comparison']['hpgc_used'] is False
    assert len(manifest['summary']) == 6
    assert len(manifest['oracle_controls']) == 4
    with (output / 'comparison.csv').open() as f:
        compact = list(csv.DictReader(f))
    assert len(compact) == 6
    assert {r['Output'] for r in compact} == {'Original reverse output', 'P1', 'Terminal Correction'}
    assert {r['HPGC'] for r in compact} == {'False'}
    with (output / 'per_sample.csv').open() as f:
        detailed = list(csv.DictReader(f))
    assert len(detailed) == 9
    for index in range(0, len(detailed), 3):
        group = detailed[index:index+3]
        assert {r['output'] for r in group} == {'state_x0', 'last_prediction', 'corrected_x0'}
        for key in ('observed_sha256', 'gt_sha256', 'msi_sha256', 'HR_valid_pixels', 'LR_valid_pixels'):
            assert len({r[key] for r in group}) == 1
    base = pipeline.build_progressive_process(pipeline._config(args))
    traces = json.loads((output / 'traces.json').read_text())
    for trace in traces:
        with np.load(output / trace['archive']) as saved:
            assert not any('refined' in k for k in saved.files)
            process = base if trace['condition'] == 'registered' else pipeline._process_from_estimate(
                base, torch.tensor(saved['estimated_rigid']), torch.tensor(saved['estimated_local']))
            corrected, residual = terminal_residual_correction(
                torch.tensor(saved['state_x0']), torch.tensor(saved['last_prediction']),
                torch.tensor(saved['terminal_state']), process)
            np.testing.assert_array_equal(saved['corrected_x0'], corrected.numpy())
            np.testing.assert_array_equal(saved['estimated_terminal_residual'], residual.numpy())
    for filename in ('paired_changes.csv', 'improvement_rates.csv', 'validation_statistics.csv'):
        assert (output / filename).is_file()
