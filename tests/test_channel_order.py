"""Tests for the landmark channel order contract (Notion: Visibility regression branch, 0.4)."""
import nrrd
import numpy as np
import pandas as pd
import pytest
import torch
import torchio as tio
import yaml

from dataset.MyDataset import MyDataset, get_idx_dl

DEFAULT_LMKS = ['prn', 'n', 'sn', 'enL', 'enR']
SHUFFLED_LMKS = ['enR', 'sn', 'n', 'enL', 'prn']
VOLUME_SIZE = 16
# Scan 0 has 'prn' and 'sn' but not 'n': a substring test would wrongly mark 'n' visible.
VISIBLES_PER_SCAN = [['prn', 'sn'], ['n', 'enL', 'enR'], ['prn', 'n', 'sn', 'enL', 'enR']]


def get_coords_by_lmk():
    """Helper: one distinct integer voxel coordinate per landmark, independent of the config order."""
    return {lmk: (2 + 3 * k, 3 + 2 * k, 4 + k) for k, lmk in enumerate(DEFAULT_LMKS)}


def write_scan_files(root, scan_idx):
    """Helper for build_dataset: write one empty volume and a landmark CSV with reversed row order."""
    volume = np.zeros((VOLUME_SIZE,) * 3, dtype=np.float32)
    nrrd.write(str(root / f'scan_{scan_idx}.nrrd'), volume, {'spacings': [1.0, 1.0, 1.0]}, index_order='F')
    rows = [{'label': lmk, 'x': x, 'y': y, 'z': z} for lmk, (x, y, z) in get_coords_by_lmk().items()]
    pd.DataFrame(rows[::-1]).to_csv(root / f'scan_{scan_idx}.csv', index=False)


def build_dataset(root, lmks):
    """Create a MyDataset over three synthetic scans, ordered like lmks."""
    for scan_idx in range(len(VISIBLES_PER_SCAN)):
        write_scan_files(root, scan_idx)
    dataframe = pd.DataFrame({
        'mscan': [f'scan_{i}.nrrd' for i in range(len(VISIBLES_PER_SCAN))],
        'mcsv': [f'scan_{i}.csv' for i in range(len(VISIBLES_PER_SCAN))],
        'nsid': [f'scan_{i}' for i in range(len(VISIBLES_PER_SCAN))],
        'npid': [1000 + i for i in range(len(VISIBLES_PER_SCAN))],
        'week': [20, 21, 22],
        'visibles': [str(visibles) for visibles in VISIBLES_PER_SCAN],
        'set': [0, 0, 0],
    })
    return MyDataset(dataframe, str(root), (3, 1e-6, False, False), list(lmks), 'F', tio.Compose([]))


@pytest.mark.parametrize('lmks', [DEFAULT_LMKS, SHUFFLED_LMKS])
def test_vis_t_follows_lmks_order(tmp_path, lmks):
    dataset = build_dataset(tmp_path, lmks)
    for idx, visibles in enumerate(VISIBLES_PER_SCAN):
        expected = [float(lmk in visibles) for lmk in lmks]
        assert dataset[idx]['vis_t'].tolist() == expected


@pytest.mark.parametrize('lmks', [DEFAULT_LMKS, SHUFFLED_LMKS])
def test_heatmap_channel_i_peaks_at_lmk_i(tmp_path, lmks):
    dataset = build_dataset(tmp_path, lmks)
    target = torch.as_tensor(dataset[0]['target'])
    coords = torch.as_tensor(dataset[0]['coords'])
    for i, lmk in enumerate(lmks):
        heatmap = target[i, 0]
        peak = np.unravel_index(int(heatmap.argmax()), tuple(heatmap.shape))
        assert tuple(int(v) for v in peak) == get_coords_by_lmk()[lmk]
        assert coords[i].tolist() == list(get_coords_by_lmk()[lmk])


def test_n_is_not_visible_when_only_prn_is(tmp_path):
    dataset = build_dataset(tmp_path, DEFAULT_LMKS)
    assert dataset.get_vis_t(0)[DEFAULT_LMKS.index('n')] == 0


@pytest.mark.parametrize('lmks', [DEFAULT_LMKS, SHUFFLED_LMKS])
def test_get_metadata_matches_getitem(tmp_path, lmks):
    dataset = build_dataset(tmp_path, lmks)
    for idx in range(len(dataset)):
        light, heavy = dataset.get_metadata(idx), dataset[idx]
        assert light['name'] == heavy['name']
        assert torch.equal(light['vis_t'], heavy['vis_t'])
        assert torch.equal(light['coords'], torch.as_tensor(heavy['coords']))


@pytest.mark.parametrize('lmks', [DEFAULT_LMKS, SHUFFLED_LMKS])
def test_idx_loader_batch_shape_and_order(tmp_path, lmks):
    dataset = build_dataset(tmp_path, lmks)
    batch = next(iter(get_idx_dl(dataset, batch_size=3)))
    assert tuple(batch['vis_t'].shape) == (3, len(lmks))
    assert tuple(batch['coords'].shape) == (3, len(lmks), 3)
    for idx in range(3):
        assert torch.equal(batch['vis_t'][idx], dataset.get_vis_t(idx))


def write_params_yaml(experiment_dir, lmks):
    """Helper for the checkpoint tests: the params.yaml that fetusnet.py saves, reduced to lmks."""
    with open(experiment_dir / 'params.yaml', 'w') as f:
        yaml.dump({'lmks': list(lmks)}, f)


def test_checkpoint_check_accepts_same_order(tmp_path):
    from utils import check_lmks_match_checkpoint
    write_params_yaml(tmp_path, DEFAULT_LMKS)
    check_lmks_match_checkpoint(DEFAULT_LMKS, str(tmp_path))


def test_checkpoint_check_rejects_shuffled_order(tmp_path):
    from utils import check_lmks_match_checkpoint
    write_params_yaml(tmp_path, DEFAULT_LMKS)
    with pytest.raises(Exception):
        check_lmks_match_checkpoint(SHUFFLED_LMKS, str(tmp_path))


@pytest.mark.skip(reason="VisibilityHead does not exist yet; enable it in the first commit of the head.")
def test_vis_logits_size_equals_num_lmks():
    pass
