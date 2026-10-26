"""Tests for forgenius_validate's split logic (no network, no FORGENIUS data)."""

import numpy as np

import forgenius_validate


def _toy_dataset(n_gcus: int = 12, trees_per_gcu: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"GCU{g:05d}" for g in range(n_gcus)], trees_per_gcu)
    centers = rng.uniform([40.0, -5.0], [65.0, 30.0], size=(n_gcus, 2))
    y = np.repeat(centers, trees_per_gcu, axis=0)
    X = rng.integers(0, 3, size=(len(groups), 20)).astype(np.float32)
    return X, y, groups


def test_group_folds_never_share_a_gcu_between_train_and_test():
    _, _, groups = _toy_dataset()
    for train_idx, test_idx in forgenius_validate.group_folds(groups):
        assert set(groups[train_idx]).isdisjoint(groups[test_idx])


def test_group_folds_cover_every_sample_exactly_once():
    _, _, groups = _toy_dataset()
    seen = np.concatenate([test for _, test in forgenius_validate.group_folds(groups)])
    assert sorted(seen.tolist()) == list(range(len(groups)))


def test_group_folds_cap_folds_at_number_of_gcus():
    _, _, groups = _toy_dataset(n_gcus=3)
    assert len(list(forgenius_validate.group_folds(groups, n_splits=5))) == 3


def test_group_split_baseline_excludes_held_out_gcu():
    X, y, groups = _toy_dataset()
    y_true, preds, baseline = forgenius_validate.evaluate(X, y, groups, group_split=True)
    assert y_true.shape == preds.shape == baseline.shape == y.shape
    for train_idx, test_idx in forgenius_validate.group_folds(groups):
        np.testing.assert_allclose(baseline[test_idx], np.tile(y[train_idx].mean(axis=0), (len(test_idx), 1)))


def test_random_split_returns_quarter_holdout():
    X, y, groups = _toy_dataset()
    y_true, preds, baseline = forgenius_validate.evaluate(X, y, groups, group_split=False)
    assert len(y_true) == len(preds) == len(baseline) == 30
