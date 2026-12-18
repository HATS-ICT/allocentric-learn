"""Linear probes on frozen features (Sec. 4.2, Appendix D).

Two probe families are fit on identical rows:

* ``converged``: features standardized with training statistics, then exact ridge regression
  with an unpenalized intercept, or full-batch float64 L-BFGS logistic / softmax regression.
  The regularization strength is selected on validation loss, and an optimum on the grid edge
  extends the grid, at most twice.
* ``historical``: the 20-epoch probe of the benchmark, an ``nn.Linear`` on raw features trained
  with AdamW (lr 4e-4, no weight decay, batch 16, 2 accumulation steps), read out at the epoch of
  minimum validation loss (``historical_best``) and after the last epoch (``historical_last``).
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from allocentric.metrics import score
from allocentric.tasks import Task

RIDGE_GRID = [10.0**k for k in range(-6, 7)]
LOGIT_GRID = [10.0**k for k in range(-6, 3)]
PIN = 30.0  # bias magnitude of an output that the training labels cannot identify


def standardize(Xtr: np.ndarray, *others: np.ndarray):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    constant = sd < 1e-8
    sd = np.where(constant, 1.0, sd)
    return [(X - mu) / sd for X in (Xtr, *others)], {"n_constant_features": int(constant.sum())}


def fit_ridge(Xtr, ytr, Xva, yva):
    """Exact ridge for every grid value from one eigendecomposition."""
    ym = ytr.mean(0)
    evals, evecs = np.linalg.eigh(Xtr.T @ Xtr / len(Xtr))
    proj = evecs.T @ (Xtr.T @ (ytr - ym) / len(Xtr))
    grid, expansions = list(RIDGE_GRID), 0
    while True:
        Ws = [
            evecs @ (proj / ((evals + lam)[:, None] if proj.ndim == 2 else evals + lam))
            for lam in grid
        ]
        mse = [float(np.mean((Xva @ W + ym - yva) ** 2)) for W in Ws]
        best = int(np.argmin(mse))
        edge = best in (0, len(grid) - 1)
        if not edge or expansions == 2:
            break
        grid = (
            [grid[0] / 100, grid[0] / 10, *grid]
            if best == 0
            else [*grid, grid[-1] * 10, grid[-1] * 100]
        )
        expansions += 1
    W = Ws[best]
    info = {"lambda": grid[best], "val_mse": mse[best], "boundary_optimum": edge}
    return (lambda X: X @ W + ym), info


def _lbfgs(X, Y, form, lam, k, W0=None, tol=1e-6, max_rounds=40):
    """Regularized logistic or softmax regression of the outputs that training labels identify.

    A class absent from training, or a label column without positives (or negatives), has its
    maximum-likelihood bias at infinity, so its weights are pinned to 0 and its bias to -/+PIN.
    """
    if form == "multi_cls":
        present = np.unique(Y.astype(int))
        active, remap = np.isin(np.arange(k), present), np.full(k, -1)
        remap[present] = np.arange(len(present))
        Yt, pinned = torch.from_numpy(remap[Y.astype(int)]), np.full(k, -PIN)
    else:
        Ym = Y.reshape(len(Y), -1)
        pos = Ym.sum(0)
        active, pinned = (pos > 0) & (pos < len(Ym)), np.where(pos == 0, -PIN, PIN)
        Yt = torch.from_numpy(Ym[:, active])
    Xt, mask = torch.from_numpy(X), torch.from_numpy(active)
    W = (
        torch.zeros(X.shape[1] + 1, int(active.sum()), dtype=torch.float64)
        if W0 is None
        else W0[:, mask].clone()
    ).requires_grad_(True)
    thresh = tol * max(1.0, lam)
    opt = torch.optim.LBFGS(
        [W],
        lr=1,
        max_iter=200,
        history_size=50,
        line_search_fn="strong_wolfe",
        tolerance_grad=thresh,
        tolerance_change=1e-14,
    )

    def objective():
        z = Xt @ W[:-1] + W[-1]
        loss = (
            F.cross_entropy(z, Yt)
            if form == "multi_cls"
            else F.binary_cross_entropy_with_logits(z, Yt)
        )
        return loss + 0.5 * lam * (W[:-1] ** 2).sum()

    def closure():
        opt.zero_grad()
        loss = objective()
        loss.backward()
        return loss

    for rounds in range(1, max_rounds + 1):  # noqa: B007, rounds is reported
        opt.step(closure)
        closure()
        gmax = W.grad.abs().max().item()
        if gmax < thresh:
            break
    full = torch.zeros(X.shape[1] + 1, k, dtype=torch.float64)
    full[-1] = torch.from_numpy(pinned)
    full[:, mask] = W.detach()
    info = {"converged": gmax < thresh, "grad_max": gmax, "lbfgs_rounds": rounds}
    return full, {**info, "pinned_outputs": np.flatnonzero(~active).tolist()}


def _logits(W, X):
    return (torch.from_numpy(X) @ W[:-1] + W[-1]).numpy()


def _val_loss(z, y, form):
    z = torch.from_numpy(z)
    if form == "multi_cls":
        return F.cross_entropy(z, torch.from_numpy(y).long()).item()
    return F.binary_cross_entropy_with_logits(z, torch.from_numpy(y.reshape(len(y), -1))).item()


def fit_logistic(Xtr, ytr, Xva, yva, form, k):
    """Warm-started regularization path from strong to weak, selected on validation loss."""
    grid, expansions, fits, W = sorted(LOGIT_GRID, reverse=True), 0, {}, None
    while True:
        for lam in grid:
            if lam not in fits:
                W, info = _lbfgs(Xtr, ytr, form, lam, k, W0=W)
                fits[lam] = (_val_loss(_logits(W, Xva), yva, form), W, info)
            W = fits[lam][1]
        lams = sorted(fits)
        best = min(lams, key=lambda lam: fits[lam][0])
        edge = best in (lams[0], lams[-1])
        if not edge or expansions == 2:
            break
        grid = [lams[0] / 10, lams[0] / 100] if best == lams[0] else [lams[-1] * 100, lams[-1] * 10]
        W, expansions = fits[best][1], expansions + 1
    loss, W, info = fits[best]
    info = {"lambda": best, "val_loss": loss, "boundary_optimum": edge, "selected": info}
    return (lambda X: _logits(W, X)), info


def fit_historical(Xtr, ytr, Xva, yva, form, k, seed=42, epochs=20, batch=16, accum=2):
    """The benchmark's 20-epoch probe, replayed on cached features."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    head = torch.nn.Linear(Xtr.shape[1], k)
    opt = torch.optim.AdamW(head.parameters(), lr=4e-4, weight_decay=0.0)
    (Xt, Xv), (yt, yv) = (
        (torch.from_numpy(X).float() for X in (Xtr, Xva)),
        (torch.from_numpy(ytr), torch.from_numpy(yva)),
    )

    def loss_of(z, y):
        if form == "multi_cls":
            return F.cross_entropy(z, y.long())
        z = z.squeeze(-1) if form == "binary_cls" or z.shape[-1] == 1 else z
        return (F.mse_loss if form == "regression" else F.binary_cross_entropy_with_logits)(
            z, y.float()
        )

    best, nb = (float("inf"), None, -1), len(Xt) // batch  # drop_last, as in the benchmark loader
    for epoch in range(epochs):
        perm = torch.randperm(len(Xt), generator=gen)
        opt.zero_grad()
        for b in range(nb):
            idx = perm[b * batch : (b + 1) * batch]
            (loss_of(head(Xt[idx]), yt[idx]) / accum).backward()
            if (b + 1) % accum == 0 or b + 1 == nb:
                opt.step()
                opt.zero_grad()
        with torch.no_grad():
            val = loss_of(head(Xv), yv).item()
        if val < best[0]:
            best = (val, {n: v.clone() for n, v in head.state_dict().items()}, epoch)

    def predictor(state):
        return lambda X: (
            F.linear(torch.from_numpy(X).float(), *state.values()).detach().double().numpy()
        )

    info = {"best_epoch": best[2], "best_val_loss": best[0], "seed": seed}
    return {"best": predictor(best[1]), "last": predictor(head.state_dict())}, info


def fit_task(task: Task, X: np.ndarray, families: list[str], seed: int = 42) -> tuple[dict, dict]:
    """Fit the requested probe families on one task; returns the JSON record and the scores."""
    t0 = time.time()
    tr, va, te = (task.partition == p for p in ("train", "val", "test"))
    ytr, yva, yte = task.y[tr], task.y[va], task.y[te]
    record = {
        "task": task.name,
        "family": "matched" if task.name.endswith("__matched") else "benchmark",
        "ml_form": task.form,
        "rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
        "test_matches": len(set(task.match_id[te].tolist())),
        "probes": {},
    }
    if task.form == "multi_label_cls":
        support = yte.sum(0)
        record["evaluable_labels"] = np.flatnonzero((support > 0) & (support < len(yte))).tolist()
        record["test_support"] = support.astype(int).tolist()
    fits = {}
    if "converged" in families:
        (Str, Sva, Ste), record["standardization"] = standardize(X[tr], X[va], X[te])
        f, info = (
            fit_ridge(Str, ytr, Sva, yva)
            if task.form == "regression"
            else fit_logistic(Str, ytr, Sva, yva, task.form, task.k)
        )
        fits["converged"] = (f, info, Sva, Ste)
    if "historical" in families:
        preds, info = fit_historical(X[tr], ytr, X[va], yva, task.form, task.k, seed=seed)
        fits.update({f"historical_{w}": (f, info, X[va], X[te]) for w, f in preds.items()})
    exports = {
        "window_id": task.window_id,
        "match_id": task.match_id,
        "partition": task.partition,
        "y": task.y,
    }
    for name, (f, info, Xv, Xs) in fits.items():
        exports[f"{name}_val"], exports[f"{name}_test"] = f(Xv), f(Xs)
        record["probes"][name] = {
            "fit": info,
            "test": score(task.form, yte, exports[f"{name}_test"]),
        }
    record["seconds"] = round(time.time() - t0, 1)
    return record, exports
