"""Lab 4: an interrupted save must not leave a cut-off run log."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from r7021e_fast_slam import evaluation
from r7021e_fast_slam.evaluation import RunLogger, StepInfo, load_run


def logger(cfg, folder, steps):
    cfg.log_dir, cfg.run_name = str(folder), 'run'
    log = RunLogger(cfg)
    for k in range(steps):
        log.add(0.1 * k, [k, 0.0, 0.0], [k, 0.5, 0.0], None, StepInfo(n_eff=5.0 + k, best_index=k), 100 + k)
    log.set_final_map(SimpleNamespace(log_odds=np.arange(6.0).reshape(2, 3), res=0.05, origin=[-1.0, -2.0]))
    return log


def names(folder):
    return sorted(p.name for p in folder.iterdir())


def cut_off_npz(monkeypatch):
    """Half a file, then the exception that Ctrl-C raised inside numpy."""
    def save(path, **_):
        with open(path, 'wb') as f:
            f.write(b'half a file')
        raise KeyboardInterrupt
    monkeypatch.setattr(evaluation.np, 'savez_compressed', save)


def test_saved_run_log_reads_back_the_same(cfg, tmp_path):
    path = logger(cfg, tmp_path, 3).save()
    run = load_run(path)
    assert names(tmp_path) == ['run.json', 'run.npz']
    assert run['t'] == pytest.approx([0.0, 0.1, 0.2])
    assert run['est'].tolist() == [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    assert run['odom'].tolist() == [[0, 0.5, 0], [1, 0.5, 0], [2, 0.5, 0]]
    assert np.isnan(run['gt']).all() and not run['has_ground_truth']
    assert run['n_eff'].tolist() == [5, 6, 7]
    assert run['best_index'].tolist() == [0, 1, 2]
    assert run['map_bytes'].tolist() == [100, 101, 102]
    assert run['has_map'] and run['map_log_odds'].tolist() == [[0, 1, 2], [3, 4, 5]]
    assert run['map_resolution'] == 0.05 and run['map_origin'].tolist() == [-1, -2]
    assert run['params']['num_particles'] == cfg.num_particles


def test_interrupted_save_leaves_no_file(cfg, tmp_path, monkeypatch):
    cut_off_npz(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        logger(cfg, tmp_path, 3).save()
    assert names(tmp_path) == []


def test_interrupted_save_keeps_the_older_log(cfg, tmp_path, monkeypatch):
    path = logger(cfg, tmp_path, 3).save()
    before = path.read_bytes(), path.with_suffix('.json').read_bytes()
    cut_off_npz(monkeypatch)
    cfg.num_particles += 1
    with pytest.raises(KeyboardInterrupt):
        logger(cfg, tmp_path, 4).save()
    assert names(tmp_path) == ['run.json', 'run.npz']
    assert (path.read_bytes(), path.with_suffix('.json').read_bytes()) == before
    assert len(load_run(path)['t']) == 3
    assert json.loads(before[1])['num_particles'] == cfg.num_particles - 1


def test_json_gets_its_final_name_first(cfg, tmp_path, monkeypatch):
    """So a finished .npz is never without its parameters."""
    order, replace = [], evaluation.os.replace
    monkeypatch.setattr(evaluation.os, 'replace', lambda a, b: (order.append(b.suffix), replace(a, b)))
    logger(cfg, tmp_path, 3).save()
    assert order == ['.json', '.npz']
