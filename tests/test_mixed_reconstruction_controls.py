"""Matched mixed observations, geometry, endpoints and actual 10x10 tests."""
import copy
import csv
import hashlib
import json
import random

import numpy as np
import pytest
import torch

import mixed_reconstruction_controls as mixed
import reconstruction_controls as controls
import train_reconstruction_controls as runner
from cdrdi_geometry import spectral_project
from degradations.deformation_aware import DeformationAwareProgressiveDegradation
from innovation1 import terminal_residual_correction
from models.cdrdi_residual_solver import LearnedPhysicalResidualSolver
from utils import set_seed


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def setup(tmp_path):
    with torch.random.fork_rng(devices=[]):
        geometry = LearnedPhysicalResidualSolver(3, base_channels=8, control_grid=5)
    path = tmp_path / 'geometry.pth'
    torch.save({'model': geometry.state_dict(), 'extra': {'dataset': 'PaviaU'}}, path)
    info = dict(n_bands=7, n_msi_bands=3, srf_weights=np.full((3, 7), 1/7, np.float32),
                protocol='synthetic mixed-control fixture', train_samples=1, validation_samples=1, test_samples=1)

    def config(experiment, *extra):
        return runner.parse_args(['--experiment', experiment, '--train_condition', 'mixed', '--device', 'cpu',
            '--geometry_checkpoint', str(path), '--geometry_steps', '1', '--geometry_base_channels', '8',
            '--base_channels', '8', '--spectral_hidden', '2', '--time_dim', '32', '--diffusion_steps', '4',
            '--patch_size', '32', '--stride', '32', '--test_size', '32', '--batch_size', '1',
            '--epochs', '1', '--eval_interval', '1', '--save_interval', '1', '--eval_cases', '1',
            '--checkpoint_root', str(tmp_path/'weights'), '--log_root', str(tmp_path/'logs'),
            '--output_root', str(tmp_path/'outputs'), *extra])

    generator = torch.Generator().manual_seed(71)
    gt = .05 + .8 * torch.rand(1, 7, 32, 32, generator=generator)
    srf = torch.tensor(info['srf_weights'])
    msi = spectral_project(gt, srf)
    loader = torch.utils.data.DataLoader([{'gt': gt[0], 'hr_msi': msi[0]}], batch_size=1)
    return config, info, gt, msi, loader


def test_scratch_initialization_is_identical_and_registered_paths_are_unchanged(setup):
    config, info, _, _, _ = setup
    states = []
    for experiment in controls.EXPERIMENTS:
        cfg = config(experiment)
        set_seed(10)
        runtime = runner.build_runtime(cfg, info, torch.device('cpu'))
        states.append(controls.build_model(cfg, info, 'cpu').state_dict())
        process = runtime.from_geometry(torch.zeros(1, 3), torch.zeros(1, 2, 32, 32))
        sampled = process.sample_timesteps(3, rng=random.Random(3), device='cpu', boundary_probability=.2, boundary_radius=1)
        assert sampled.shape == (3,) and sampled.min() >= 1 and sampled.max() <= 4
        assert all(not p.requires_grad for p in runtime.geometry_model.parameters())
        assert 'mixed_reconstruction_controls' in str(runner.run_paths(cfg)['best'])
    for state in states[1:]:
        for key in state:
            torch.testing.assert_close(state[key], states[0][key], atol=0, rtol=0)
    registered = copy.copy(config('single_step'))
    registered.train_condition = 'registered'
    set_seed(10)
    original = controls.build_model(registered, info, 'cpu')
    for key in states[0]:
        torch.testing.assert_close(original.state_dict()[key], states[0][key], atol=0, rtol=0)
    assert '/reconstruction_controls/' in str(runner.run_paths(registered)['best'])
    assert 'geometry_checkpoint_sha256' not in runner.protocol_signature(registered, info)


def test_generic_middle_has_geometry_but_no_sensor_and_shared_oracle_endpoint(setup, monkeypatch):
    config, info, gt, _, _ = setup
    cfg = config('generic_cold')
    runtime = mixed.MixedControlContext(cfg, info, 'cpu')
    local = torch.zeros(1, 2, 32, 32)
    true = DeformationAwareProgressiveDegradation(runtime.physical, rigid=torch.tensor([[2., -1., 1.]]), local_field=local)
    observed = true.terminal_observation(gt)
    process = runtime.from_geometry(torch.tensor([[1.2, -.4, .5]]), local)
    physical = controls.MatchedObservationProcess(process.observation_process, process.observation_process)
    q = process.terminal_state(observed, target_size=(32, 32))
    torch.testing.assert_close(q, physical.terminal_state(observed, target_size=(32, 32)), atol=0, rtol=0)
    torch.testing.assert_close(process.state_at(gt, 4), physical.state_at(gt, 4), atol=0, rtol=0)
    assert not torch.allclose(process.state_at(gt, 2), physical.state_at(gt, 2))
    assert float((q - process.state_at(gt, 4)).square().mean()) > 1e-8
    torch.testing.assert_close(process.training_state(gt, observed, torch.tensor([4])), q, atol=0, rtol=0)
    state = q.clone()
    for t in range(4, 0, -1):
        state = process.reverse_update(state, gt, t)
    corrected, _ = terminal_residual_correction(state, gt, q, process)
    torch.testing.assert_close(corrected, gt, atol=2e-5, rtol=0)

    def forbidden(*a, **kw):
        raise AssertionError('Generic middle used the physical sensor')

    monkeypatch.setattr(process.observation_process.operator, 'degrade_at', forbidden)
    monkeypatch.setattr(process.observation_process.operator, 'adjoint_at', forbidden)
    assert torch.isfinite(process.state_at(gt, 1)).all()
    torch.testing.assert_close(process.state_at(gt, 0), gt, atol=0, rtol=0)


def test_direct_uses_actual_observation_once_without_trajectory_or_correction(setup, monkeypatch):
    config, info, gt, msi, _ = setup
    cfg = config('single_step')
    runtime = mixed.MixedControlContext(cfg, info, 'cpu')
    observed = runtime.synthesize(gt, mixed.make_generator('cpu', 13), training=True)
    process = runtime.from_observation(observed, msi)
    q = process.terminal_state(observed, target_size=(32, 32))
    calls = []

    class Model(torch.nn.Module):
        requires_msi = True

        def forward(self, x, m, t):
            calls.append((x.clone(), t.clone()))
            return x + .01

    def forbidden(*a, **kw):
        raise AssertionError('Direct tried to synthesize aligned LR or perform diffusion')

    monkeypatch.setattr(process, 'terminal_observation', forbidden)
    monkeypatch.setattr(process, 'training_state', forbidden)
    monkeypatch.setattr(process, 'state_at', forbidden)
    monkeypatch.setattr(process, 'reverse_update', forbidden)
    prediction, returned_lr = controls.training_prediction(Model(), process, gt, msi, cfg,
        random.Random(10), observed_lr=observed)
    assert returned_lr is observed and len(calls) == 1
    torch.testing.assert_close(calls[0][0], q, atol=0, rtol=0)
    assert calls[0][1].item() == 4
    torch.testing.assert_close(controls.predict(Model(), process, observed, msi, cfg), prediction, atol=0, rtol=0)
    assert len(calls) == 2


def test_real_scratch_training_and_100_case_shared_main_table_test(setup):
    config, info, _, _, loader = setup
    rows, fingerprints = [], []
    geometry_hash = hashlib.sha256(open(config('single_step').geometry_checkpoint, 'rb').read()).hexdigest()
    for experiment in ('single_step', 'generic_cold'):
        cfg = config(experiment)
        assert cfg.cases == 10 and cfg.geometry_seeds == list(range(10001, 10011))
        paths = runner.train(cfg, loader, loader, info, 'cpu')
        state = torch.load(paths['best'], weights_only=False)
        assert state['epoch'] == 1 and state['updates'] == 1
        assert state['extra']['control_protocol']['predictor_initialization'].startswith('scratch')
        assert state['validation']['selection_condition'] == 'warp'
        assert state['validation']['warp_observations'] == 1
        fingerprints.append(state['validation']['input_sha256'])
        runtime = runner.build_runtime(cfg, info, 'cpu')
        set_seed(10)
        initial = controls.build_model(cfg, info, 'cpu').state_dict()
        assert any(not torch.equal(v, initial[k]) for k, v in state['model'].items())
        rows.append(runner.test(cfg, loader, info, 'cpu'))
        details = paths['output']/'main_table'
        summary = json.loads((details/'summary.json').read_text())
        assert summary['complete'] and summary['test_conditions']['warp_observations'] == 100
        assert summary['Warp']['n_geometry_seeds'] == 10
        assert len(summary['per_seed']) == 10
        assert summary['test_conditions']['model']['no_HPGC'] is True
        assert all(torch.isfinite(torch.tensor(v)) for v in summary['Warp']['mean'].values())
    assert len(set(fingerprints)) == 1
    assert len({row['params'] for row in rows}) == 1
    assert [row['predictor_calls'] for row in rows] == [1, 4]
    assert hashlib.sha256(open(config('single_step').geometry_checkpoint, 'rb').read()).hexdigest() == geometry_hash
    # Both methods must see exactly the same actual 100 physical observations.
    observations = []
    for experiment in ('single_step', 'generic_cold'):
        path = runner.run_paths(config(experiment))['output']/'main_table'
        observations.append([json.loads(line)['observed_sha256']
            for seed in range(10001, 10011) for line in (path/f'seed_{seed}.jsonl').read_text().splitlines()])
    assert len(observations[0]) == 100 and observations[0] == observations[1]
    combined = runner.run_paths(config('single_step'))['output'].parents[1]/'summary.csv'
    with combined.open(encoding='utf-8-sig') as handle:
        assert len(list(csv.DictReader(handle))) == 2


def test_mixed_protocol_rejects_registered_control_and_other_geometry(setup, tmp_path):
    config, info, _, _, _ = setup
    cfg = config('generic_cold')
    signature = runner.protocol_signature(cfg, info)
    registered = copy.copy(cfg)
    registered.train_condition = 'registered'
    path = tmp_path/'registered.pth'
    torch.save({'extra': {'control_protocol': runner.protocol_signature(registered, info)}}, path)
    with pytest.raises(ValueError, match='protocol mismatch'):
        runner.load_state(path, signature)
    other = copy.copy(cfg)
    other.geometry_steps += 1
    assert runner.protocol_signature(other, info) != signature


@pytest.mark.parametrize('experiment', ['generic_cold', 'physical_cold'])
@pytest.mark.parametrize('times', [[1, 2, 3, 4], [2, 2, 1, 4], [1, 3]])
def test_batched_timestep_states_preserve_each_samples_geometry(setup, experiment, times):
    config, info, original_gt, _, _ = setup
    cfg = config(experiment)
    runtime = mixed.MixedControlContext(cfg, info, 'cpu')
    batch = len(times)
    gt = original_gt.repeat(batch, 1, 1, 1)
    gt = (gt + torch.arange(batch)[:, None, None, None] * .01).clamp_max(.99)
    rigid = torch.tensor([[.2, -.3, .1], [1.3, -.6, .4], [-1.8, .9, -.8], [2.4, .3, -1.]])[:batch]
    local = torch.zeros(batch, 2, 32, 32)
    grid = torch.linspace(-1, 1, 32)
    for i in range(batch):
        local[i, 0] = .1 * (i+1) * grid[:, None].sin()
        local[i, 1] = .1 * (i+1) * grid[None, :].cos()
    truth = rigid.clone()
    truth[:, 0] += .6
    observed = DeformationAwareProgressiveDegradation(runtime.physical, rigid=truth, local_field=local * 1.1).terminal_observation(gt)
    process = runtime.from_geometry(rigid, local)
    timesteps = torch.tensor(times)
    actual = process.training_state(gt, observed, timesteps)
    expected = []
    for index, t in enumerate(times):
        individual = runtime.from_geometry(rigid[index:index+1], local[index:index+1])
        x = gt[index:index+1]
        terminal = individual.terminal_state(observed[index:index+1], target_size=(32, 32))
        expected.append(terminal if t == cfg.diffusion_steps else
                        individual.state_at(x, t) + terminal - individual.state_at(x, cfg.diffusion_steps))
    torch.testing.assert_close(actual, torch.cat(expected), atol=2e-5, rtol=2e-5)
    terminal_mask = timesteps == cfg.diffusion_steps
    if terminal_mask.any():
        q = process.terminal_state(observed, target_size=(32, 32))
        torch.testing.assert_close(actual[terminal_mask], q[terminal_mask], atol=0, rtol=0)
    if len(times) == 4:
        # This is the old slicing path: images are filtered but fixed geometry
        # is not. Keep the exact user-reported failure covered by the fixture.
        from innovation1 import batch_state_at
        with pytest.raises(ValueError, match='geometry batch=4 does not match data batch='):
            batch_state_at(process, gt, timesteps)


def test_real_generic_training_with_batch_four_and_partial_last_batch(setup, monkeypatch):
    config, info, _, _, validation = setup
    cfg = config('generic_cold', '--batch_size', '4')
    info = {**info, 'train_samples': 6}
    generator = torch.Generator().manual_seed(128)
    gt = .05 + .8 * torch.rand(6, 7, 32, 32, generator=generator)
    msi = spectral_project(gt, torch.tensor(info['srf_weights']))
    dataset = [{'gt': x, 'hr_msi': y} for x, y in zip(gt, msi)]
    loader = torch.utils.data.DataLoader(dataset, batch_size=4)
    sampled_batches = []

    def distinct_steps(self, batch_size, *, device, **kwargs):
        sampled_batches.append(batch_size)
        return torch.arange(1, batch_size+1, device=device)

    monkeypatch.setattr(controls.MatchedObservationProcess, 'sample_timesteps', distinct_steps)
    paths = runner.train(cfg, loader, validation, info, 'cpu')
    state = torch.load(paths['last'], weights_only=False)
    assert sampled_batches == [4, 2]
    assert state['epoch'] == 1 and state['updates'] == 2
    assert state['extra']['configuration']['batch_size'] == 4
    assert np.isfinite(state['validation']['PSNR'])
