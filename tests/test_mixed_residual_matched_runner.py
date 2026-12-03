import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import ablate_warp_hpgc as ablation
import train_innovation3_gigi_cdrdi as trainer
import train_mixed_residual_matched as entry
from cdrdi_geometry import spectral_project


@pytest.fixture(autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_only_terminal_mode_does_not_select_state_weights():
    args = ablation.parse_args(['--diffusion_output', 'terminal_correction',
        '--state_refiner_checkpoint', '/absent/state.pth', '--residual_refiner_checkpoint', 'residual.pth'])
    assert [(mode, role, kind) for mode, role, kind in ablation.refiner_roles(args)] == [
        ('terminal_correction', 'terminal_refiner', 'full'), ('terminal_correction', 'residual_refiner', 'residual')]
    with pytest.raises(ValueError, match='currently requires'):
        ablation.parse_args(['--residual_refiner_checkpoint', 'residual.pth'])
    assert trainer._experiment_device('cpu').type == 'cpu'


def test_inherited_mixed_training_and_three_way_warp_test(tmp_path, monkeypatch):
    device = torch.device('cpu')
    args = trainer.build_arg_parser().parse_args([
        '--dataset', 'PaviaU', '--device', 'cpu', '--diffusion_output', 'terminal_correction',
        '--geometry_steps', '1', '--diffusion_steps', '4', '--geometry_base_channels', '8',
        '--diffusion_base_channels', '8', '--time_dim', '32', '--spectral_hidden', '2',
        '--refine_hidden', '8', '--heads', '1', '--epochs', '1', '--batch_size', '1',
        '--eval_cases', '1', '--eval_interval', '1', '--save_interval', '1'])
    info = {'n_bands': 31, 'n_msi_bands': 2, 'srf_weights': np.full((2, 31), 1/31)}
    geometry, diffusion = trainer._build_frozen_models(args, info, device, load_weights=False)
    for role, model in [('geometry', geometry), ('diffusion', diffusion)]:
        path = tmp_path/(role+'.pth')
        torch.save({'model': model.state_dict(), 'extra': {'dataset': 'PaviaU'}}, path)
        setattr(args, role+'_checkpoint', str(path))
    full = trainer._build_refiner(args, info, device)
    registered_extra = {k: v for k, v in vars(args).items() if k not in ('geometry_checkpoint', 'diffusion_checkpoint')}
    registered_full = tmp_path/'registered_full.pth'
    torch.save({'model': full.state_dict(), 'variant': 'full', 'extra': registered_extra}, registered_full)
    args.init_refiner_checkpoint = str(registered_full)
    reference = tmp_path/'mixed_full_terminal_correction.pth'
    torch.save({'model': full.state_dict(), 'variant': 'full', 'epoch': 1, 'extra': vars(args)}, reference)
    residual_args = copy.copy(args)
    residual_args.variant = 'residual'
    residual = trainer._build_refiner(residual_args, info, device)
    registered_residual = tmp_path/'registered_residual.pth'
    torch.save({'model': residual.state_dict(), 'variant': 'residual',
                'extra': {**registered_extra, 'variant': 'residual'}}, registered_residual)
    cli = ['--reference_checkpoint', str(reference), '--init_refiner_checkpoint', str(registered_residual),
           '--device', 'cpu', '--checkpoint_root', str(tmp_path/'mixed_control'), '--log_root', str(tmp_path/'logs')]
    _, resolved = entry.prepare(cli)
    assert all(getattr(resolved, key) == getattr(args, key) for key in entry.TRAIN_FIELDS)
    assert resolved.variant == 'residual' and resolved.diffusion_output == 'terminal_correction'
    assert resolved.initialization_audit['registered_pretraining_compared']
    assert resolved.initialization_audit['differences'] == {}
    gt_train = torch.rand(31, 64, 64, generator=torch.Generator().manual_seed(99))
    srf = torch.tensor(info['srf_weights'], dtype=torch.float32)
    train_dataset = [{'gt': gt_train, 'hr_msi': spectral_project(gt_train[None], srf)[0]}]
    loader = torch.utils.data.DataLoader(train_dataset, batch_size=1)
    monkeypatch.setattr(trainer, 'build_train_val_test_loaders', lambda cfg: (loader, loader, loader, info))
    before = {role: hashlib.sha256(Path(getattr(args, role+'_checkpoint')).read_bytes()).hexdigest()
              for role in ('geometry', 'diffusion')}
    entry.main(cli)
    saved_path = Path(trainer._checkpoint_path(resolved))
    saved = torch.load(saved_path, weights_only=False)
    assert saved['variant'] == 'residual' and saved['epoch'] == 1
    assert saved['extra']['matched_full_checkpoint_sha256'] == hashlib.sha256(reference.read_bytes()).hexdigest()
    assert saved['refiner_parameter_match']['relative_error'] <= .001
    assert torch.count_nonzero(saved['model']['out_head.weight']) > 0
    for role in ('geometry', 'diffusion'):
        assert hashlib.sha256(Path(getattr(args, role+'_checkpoint')).read_bytes()).hexdigest() == before[role]
    # Only Terminal Correction is selected; the state checkpoint deliberately does not exist.
    gt = torch.rand(31, 128, 128, generator=torch.Generator().manual_seed(103))
    test_dataset = [{'gt': gt, 'hr_msi': spectral_project(gt[None], srf)[0]}]
    test_loader = type('Loader', (), {'dataset': test_dataset})()
    monkeypatch.setattr(trainer, 'build_loaders', lambda cfg: (None, test_loader, info))
    test_cli = ['--device', 'cpu', '--diffusion_output', 'terminal_correction',
        '--state_refiner_checkpoint', '/not/mounted/state.pth', '--terminal_refiner_checkpoint', str(reference),
        '--residual_refiner_checkpoint', str(saved_path), '--geometry_checkpoint', args.geometry_checkpoint,
        '--diffusion_checkpoint', args.diffusion_checkpoint, '--geometry_steps', '1', '--diffusion_steps', '4',
        '--geometry_base_channels', '8', '--diffusion_base_channels', '8', '--time_dim', '32', '--spectral_hidden', '2',
        '--refine_hidden', '8', '--heads', '1', '--cases', '1', '--output_dir', str(tmp_path/'results')]
    calls = []
    actual_build = trainer._build_frozen_models

    def tracked_build(*a, **kw):
        g, d = actual_build(*a, **kw)
        d.register_forward_hook(lambda module, inputs, output: calls.append(1))
        return g, d

    monkeypatch.setattr(trainer, '_build_frozen_models', tracked_build)
    ablation.main(test_cli)
    assert len(calls) == 4
    with (tmp_path/'results/comparison.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert [row['Refiner'] for row in rows] == ['None', 'Residual Refiner (matched)', 'HPGC-Refiner']
    assert all(np.isfinite(float(row[key])) for row in rows for key in ('SAM_HIGH', 'SAM_LOW'))
    assert {row['Diffusion_output'] for row in rows} == {'terminal_correction'}
    assert int(rows[0]['Params_refiner']) == 0
    assert abs(int(rows[1]['Params_refiner']) - int(rows[2]['Params_refiner'])) / int(rows[2]['Params_refiner']) <= .001
    manifest = json.loads((tmp_path/'results/manifest.json').read_text())
    assert set(manifest['checkpoints']) == {'geometry', 'diffusion', 'terminal_refiner', 'residual_refiner'}
    assert (tmp_path/'results/paired_hpgc_vs_residual.csv').is_file()
    # The existing Full network cannot be used as the Residual initializer.
    with pytest.raises(ValueError, match='Registered Residual'):
        entry.prepare(cli + ['--init_refiner_checkpoint', str(registered_full)])
    # Incomplete provenance does not silently invent a different training budget.
    bad = torch.load(reference, weights_only=False)
    del bad['extra']['epochs']
    invalid = tmp_path/'invalid_full.pth'
    torch.save(bad, invalid)
    with pytest.raises(ValueError, match='epochs'):
        entry.prepare(cli + ['--reference_checkpoint', str(invalid)])
