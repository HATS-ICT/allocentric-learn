import numpy as np
import pytest

from allocentric.features import load_features, load_shard, save_shard
from allocentric.probe import _lbfgs, fit_historical, fit_ridge, fit_task, standardize
from allocentric.tasks import Task


def _data(n=600, d=12, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    return rng, X, X @ rng.normal(size=d)


def test_ridge_matches_closed_form():
    rng, X, z = _data()
    y = z + rng.normal(size=len(z))
    (S, Sv), _ = standardize(X[:400], X[400:])
    f, info = fit_ridge(S, y[:400], Sv, y[400:])
    lam, n = info["lambda"], 400
    yc = y[:400] - y[:400].mean()
    W = np.linalg.solve(S.T @ S / n + lam * np.eye(S.shape[1]), S.T @ yc / n)
    assert np.allclose(f(Sv), Sv @ W + y[:400].mean())


def test_lbfgs_pins_outputs_absent_from_training():
    rng, X, z = _data()
    y = np.digitize(z, np.quantile(z, [0.33, 0.66]))  # classes 0-2 of k = 4
    W, info = _lbfgs(X, y, "multi_cls", 1e-2, 4)
    assert info["converged"] and info["pinned_outputs"] == [3]
    assert W[-1, 3].item() == pytest.approx(-30.0) and np.all(W[:-1, 3].numpy() == 0)


def test_historical_probe_is_deterministic():
    _, X, z = _data()
    y = (z > 0).astype(float)
    a, _ = fit_historical(X[:400], y[:400], X[400:], y[400:], "binary_cls", 1, seed=3)
    b, _ = fit_historical(X[:400], y[:400], X[400:], y[400:], "binary_cls", 1, seed=3)
    assert np.array_equal(a["best"](X[400:]), b["best"](X[400:]))


def test_fit_task_scores_both_families():
    rng, X, z = _data(n=900)
    y = np.stack([(z + rng.normal(size=len(z)) > q) for q in (-1, 0, 1)], 1).astype(float)
    part = np.array(["train"] * 600 + ["val"] * 150 + ["test"] * 150)
    task = Task(
        "teammate_location_5s",
        "multi_label_cls",
        3,
        np.arange(900).astype(str),
        np.repeat(np.arange(9), 100).astype(str),
        part,
        y,
    )
    record, exports = fit_task(task, X, ["converged", "historical"])
    assert set(record["probes"]) == {"converged", "historical_best", "historical_last"}
    assert record["probes"]["converged"]["test"]["macro_auroc"] > 0.8
    assert record["probes"]["converged"]["fit"]["selected"]["converged"]
    assert exports["converged_test"].shape == (150, 3) and record["test_matches"] == 2


def test_feature_shards_round_trip(tmp_path):
    a, b, c = "a" * 20, "b" * 20, "c" * 20
    save_shard(tmp_path / "shard000of002.npz", np.array([a, b]), {"unadapted": np.ones((2, 4))})
    save_shard(tmp_path / "shard001of002.npz", np.array([c]), {"unadapted": np.zeros((1, 4))})
    index, H = load_features(tmp_path, "unadapted")
    assert index == {a: 0, b: 1, c: 2} and H.dtype == np.float16 and H[:2].all() and not H[2].any()
    ids, features = load_shard(tmp_path / "shard001of002.npz")
    assert ids.tolist() == [c] and list(features) == ["unadapted"]
    with pytest.raises(FileNotFoundError):
        load_features(tmp_path, "synchronized")
