"""Cardinality-constrained max-Sharpe optimizer.

Exact over the candidate set: every subset of size k in [min_names, max_names]
of the N candidates is enumerated (N=20 -> ~5.6e5 subsets once infeasible
cardinalities are removed), and all subsets are solved *simultaneously* on the
GPU with projected gradient ascent on the Sharpe ratio under box constraints
(min_weight <= w_i <= max_weight, sum w = 1). Sector caps and a turnover
penalty are applied per subset, the best feasible subset is chosen, and that
subset is re-solved with cvxpy (convex max-Sharpe reformulation) for a clean,
exactly-feasible solution.
"""

from __future__ import annotations

import itertools
import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from spm.accel import torch_device
from spm.config import Config
from spm.risk.filters import sector_cap_for

log = logging.getLogger(__name__)


@dataclass
class OptResult:
    weights: pd.Series
    sharpe: float
    exp_return: float
    vol: float
    objective: float
    n_subsets: int
    method: str
    sector_exposure: dict[str, float]
    turnover: float
    timings: dict[str, float] = field(default_factory=dict)
    candidates: list[str] = field(default_factory=list)
    top_alternatives: pd.DataFrame | None = None


# ---------------------------------------------------------------------------
# batched projection onto {w : sum w = 1, lo*m <= w <= hi*m}
# ---------------------------------------------------------------------------

def _project_bounded_simplex(v, mask, lo: float, hi: float, iters: int = 24):
    """v, mask: (B, N) tensors. Returns w with w_i in [lo, hi] on mask, 0 off, sum=1."""
    import torch

    lo_t = lo * mask
    hi_t = hi * mask
    tau_lo = (v - hi_t).amax(dim=1, keepdim=True)  # all at hi -> sum >= 1
    tau_hi = (v - lo_t).amax(dim=1, keepdim=True)  # all at lo -> sum <= 1
    tau_lo = tau_lo - 1.0
    tau_hi = tau_hi + 1.0
    for _ in range(iters):
        tau = 0.5 * (tau_lo + tau_hi)
        w = torch.minimum(torch.maximum(v - tau, lo_t), hi_t)
        s = w.sum(dim=1, keepdim=True)
        too_big = s > 1.0
        tau_lo = torch.where(too_big, tau, tau_lo)
        tau_hi = torch.where(too_big, tau_hi, tau)
    tau = 0.5 * (tau_lo + tau_hi)
    return torch.minimum(torch.maximum(v - tau, lo_t), hi_t)


def enumerate_subset_masks(n: int, sizes: list[int], forced: list[int]) -> np.ndarray:
    """Host-side (B, N) float32 mask matrix of all subsets."""
    forced_set = set(forced)
    free = [i for i in range(n) if i not in forced_set]
    masks = []
    for k in sizes:
        r = k - len(forced_set)
        if r < 0 or r > len(free):
            continue
        if r > 0:
            combos = np.fromiter(
                itertools.chain.from_iterable(itertools.combinations(free, r)), dtype=np.int64
            ).reshape(-1, r)
        else:
            combos = np.zeros((1, 0), dtype=np.int64)
        m = np.zeros((combos.shape[0], n), dtype=np.float32)
        if r > 0:
            rows = np.repeat(np.arange(combos.shape[0]), r)
            m[rows, combos.ravel()] = 1.0
        if forced_set:
            m[:, list(forced_set)] = 1.0
        masks.append(m)
    return np.concatenate(masks, axis=0) if masks else np.zeros((0, n), dtype=np.float32)


def batched_max_sharpe(
    mu: np.ndarray,
    cov: np.ndarray,
    rf: float,
    sizes: list[int],
    lo: float,
    hi: float,
    sector_onehot: np.ndarray,
    sector_caps: np.ndarray,
    w_current: np.ndarray | None,
    turnover_penalty: float,
    forced: list[int],
    steps: int = 200,
    lr: float = 0.05,
    sector_penalty: float = 50.0,
    device=None,
    chunk: int = 700_000,
    backend: str = "auto",
):
    """Solve every subset at once. Returns (masks, weights, objective, sharpe, sector_violation).

    backend: "cuda" (fused CuPy kernel), "torch" (batched tensor ops; CPU reference), or "auto".
    """
    from spm.optimize import kernels

    use_cuda = backend == "cuda" or (backend == "auto" and kernels.available() and len(mu) <= kernels.MAXN)
    if use_cuda:
        masks = enumerate_subset_masks(len(mu), sizes, forced)
        if masks.shape[0] == 0:
            raise ValueError("no feasible subsets")
        sector_idx = sector_onehot.argmax(axis=1)
        W, obj, sr, viol = kernels.pga_max_sharpe_cuda(
            masks, mu - rf, cov, w_current, sector_idx, sector_caps, steps, lr, lo, hi, turnover_penalty, sector_penalty
        )
        return masks, W, obj, sr, viol
    return _batched_max_sharpe_torch(
        mu, cov, rf, sizes, lo, hi, sector_onehot, sector_caps, w_current, turnover_penalty, forced, steps, lr, sector_penalty, device, chunk
    )


def _batched_max_sharpe_torch(
    mu, cov, rf, sizes, lo, hi, sector_onehot, sector_caps, w_current, turnover_penalty, forced, steps, lr, sector_penalty, device, chunk
):
    import torch

    device = device or torch_device()
    dt = torch.float32
    mu_t = torch.as_tensor(mu - rf, dtype=dt, device=device)
    cov_t = torch.as_tensor(cov, dtype=dt, device=device)
    S_t = torch.as_tensor(sector_onehot, dtype=dt, device=device)  # (N, S)
    cap_t = torch.as_tensor(sector_caps, dtype=dt, device=device)  # (S,)
    wc_t = torch.as_tensor(w_current, dtype=dt, device=device) if w_current is not None else None
    n = len(mu)
    masks = torch.as_tensor(enumerate_subset_masks(n, sizes, forced), device=device)
    B = masks.shape[0]
    if B == 0:
        raise ValueError("no feasible subsets")

    all_w, all_obj, all_sr, all_viol = [], [], [], []
    for start in range(0, B, chunk):
        m = masks[start : start + chunk]
        k = m.sum(dim=1, keepdim=True)
        w = m / k  # equal-weight start (feasible if lo <= 1/k <= hi)
        w = _project_bounded_simplex(w, m, lo, hi)
        for it in range(steps):
            Sw = w @ cov_t
            var = (w * Sw).sum(dim=1, keepdim=True).clamp_min(1e-12)
            sd = var.sqrt()
            ex = (w * mu_t).sum(dim=1, keepdim=True)
            grad = (mu_t[None, :] * sd - ex * Sw / sd) / var  # d Sharpe / d w
            if wc_t is not None and turnover_penalty > 0:
                grad = grad - turnover_penalty * 0.5 * torch.sign(w - wc_t)
            # sector cap penalty gradient
            expo = w @ S_t
            over = torch.relu(expo - cap_t)
            grad = grad - sector_penalty * (over @ S_t.T)
            step = lr / (1.0 + it / 50.0)
            w = _project_bounded_simplex(w + step * grad * m, m, lo, hi)
        Sw = w @ cov_t
        sd = (w * Sw).sum(dim=1).clamp_min(1e-12).sqrt()
        ex = (w * mu_t).sum(dim=1)
        sr = ex / sd
        obj = sr.clone()
        if wc_t is not None and turnover_penalty > 0:
            to = 0.5 * (w - wc_t).abs().sum(dim=1)
            obj = obj - turnover_penalty * to
        viol = torch.relu(w @ S_t - cap_t).amax(dim=1)
        all_w.append(w)
        all_obj.append(obj)
        all_sr.append(sr)
        all_viol.append(viol)
    W = torch.cat(all_w)
    return (
        masks.cpu().numpy(),
        W.cpu().numpy().astype(np.float64),
        torch.cat(all_obj).cpu().numpy().astype(np.float64),
        torch.cat(all_sr).cpu().numpy().astype(np.float64),
        torch.cat(all_viol).cpu().numpy().astype(np.float64),
    )


# ---------------------------------------------------------------------------
# cvxpy exact re-solve on a fixed subset
# ---------------------------------------------------------------------------

def cvxpy_max_sharpe(mu: np.ndarray, cov: np.ndarray, rf: float, lo: float, hi: float, sector_onehot: np.ndarray, sector_caps: np.ndarray) -> np.ndarray | None:
    import cvxpy as cp

    n = len(mu)
    ex = mu - rf
    if ex.max() <= 0:
        return None
    y = cp.Variable(n, nonneg=True)
    kappa = cp.sum(y)
    cons = [ex @ y == 1, y >= lo * kappa, y <= hi * kappa, sector_onehot.T @ y <= sector_caps * kappa]
    prob = cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(cov))), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:  # noqa: BLE001
        try:
            prob.solve()
        except Exception:  # noqa: BLE001
            return None
    if y.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
        return None
    w = np.asarray(y.value).ravel()
    s = w.sum()
    return w / s if s > 0 else None


def cvxpy_mean_cvar(
    scenarios: np.ndarray,
    mu: np.ndarray,
    rf: float,
    lo: float,
    hi: float,
    sector_onehot: np.ndarray,
    sector_caps: np.ndarray,
    alpha: float = 0.95,
    target_return: float = 0.10,
) -> np.ndarray | None:
    """Minimise CVaR_alpha of daily losses s.t. expected annual return >= target.
    Uses cuOpt through cvxpy when installed, else the default LP solver."""
    import cvxpy as cp

    T, n = scenarios.shape
    w = cp.Variable(n)
    z = cp.Variable(T, nonneg=True)
    v = cp.Variable()
    losses = -scenarios @ w
    cvar = v + cp.sum(z) / ((1 - alpha) * T)
    cons = [
        cp.sum(w) == 1,
        w >= lo,
        w <= hi,
        z >= losses - v,
        sector_onehot.T @ w <= sector_caps,
        mu @ w >= target_return,
    ]
    prob = cp.Problem(cp.Minimize(cvar), cons)
    solver = None
    try:
        import cuopt  # noqa: F401

        solver = "CUOPT"
    except Exception:  # noqa: BLE001
        solver = None
    try:
        prob.solve(solver=solver) if solver else prob.solve()
    except Exception:  # noqa: BLE001
        try:
            cons[-1] = mu @ w >= mu.min()
            prob = cp.Problem(cp.Minimize(cvar), cons)
            prob.solve()
        except Exception:  # noqa: BLE001
            return None
    if w.value is None:
        return None
    return np.asarray(w.value).ravel()


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def feasible_sizes(min_names: int, max_names: int, lo: float, hi: float, n: int) -> list[int]:
    """Cardinalities k with k*lo <= 1 <= k*hi and k <= n."""
    out = []
    for k in range(min_names, max_names + 1):
        if k <= n and k * lo <= 1.0 + 1e-9 and k * hi >= 1.0 - 1e-9:
            out.append(k)
    return out


def optimize_max_sharpe(
    mu: pd.Series,
    cov: pd.DataFrame,
    rf: float,
    sectors: pd.Series,
    cfg: Config,
    current_weights: pd.Series | None = None,
    must_hold: list[str] | None = None,
    scenarios: pd.DataFrame | None = None,
    backend: str = "auto",
) -> OptResult:
    t = {}
    t0 = time.perf_counter()
    oc = cfg.optimizer
    names = list(mu.index)
    n = len(names)
    lo, hi = float(oc.min_weight), float(oc.max_weight)
    sizes = feasible_sizes(int(oc.min_names), int(oc.max_names), lo, hi, n)
    if not sizes:
        raise ValueError(f"no feasible cardinality for lo={lo}, hi={hi}, n={n}")
    sec = sectors.reindex(names).fillna("Unknown")
    sec_names = sorted(sec.unique())
    onehot = np.zeros((n, len(sec_names)))
    for i, s in enumerate(sec):
        onehot[i, sec_names.index(s)] = 1.0
    caps = np.array([sector_cap_for(cfg, s) for s in sec_names])
    wc = current_weights.reindex(names).fillna(0.0).values if current_weights is not None else None
    forced = [names.index(x) for x in (must_hold or []) if x in names]
    mu_v = mu.values.astype(float)
    cov_v = cov.reindex(index=names, columns=names).values.astype(float)

    masks, W, obj, sr, viol = batched_max_sharpe(
        mu_v,
        cov_v,
        rf,
        sizes,
        lo,
        hi,
        onehot,
        caps,
        wc,
        float(oc.turnover_penalty),
        forced,
        steps=int(oc.pga_steps),
        lr=float(oc.pga_lr),
        backend=backend,
    )
    t["gpu_batch"] = time.perf_counter() - t0
    feas = viol <= 0.02
    score = np.where(feas, obj, -np.inf)
    sector_fallback = False
    if not feas.any():
        # tight sector caps: pick the least-violating high-objective subset and let
        # the exact cvxpy re-solve enforce the caps on that subset
        log.debug("no subset satisfies sector caps within tolerance; using penalised best")
        score = obj - 10 * viol
        sector_fallback = True
    order = np.argsort(-score)
    best = int(order[0])

    # alternatives table (top 10 subsets)
    alts = []
    for j in order[:10]:
        tick = [names[i] for i in np.where(masks[j] > 0)[0]]
        alts.append({"subset": ",".join(tick), "objective": score[j], "sharpe": sr[j], "n": len(tick)})
    alt_df = pd.DataFrame(alts)

    chosen_idx = np.where(masks[best] > 0)[0]
    sub_names = [names[i] for i in chosen_idx]
    t1 = time.perf_counter()
    method = "pga"
    w_final = W[best][chosen_idx]
    objective_name = str(oc.get("objective", "max_sharpe"))
    sub_onehot = onehot[chosen_idx]
    if objective_name == "mean_cvar" and scenarios is not None:
        sc = scenarios.reindex(columns=sub_names).dropna().values
        w_cvx = cvxpy_mean_cvar(sc, mu_v[chosen_idx], rf, lo, hi, sub_onehot, caps, float(oc.cvar_alpha), float(oc.cvar_target_return))
        if w_cvx is not None:
            w_final, method = w_cvx, "mean_cvar"
    else:
        w_cvx = cvxpy_max_sharpe(mu_v[chosen_idx], cov_v[np.ix_(chosen_idx, chosen_idx)], rf, lo, hi, sub_onehot, caps)
        if w_cvx is not None and np.all(w_cvx >= lo - 1e-4) and np.all(w_cvx <= hi + 1e-4):
            w_final, method = w_cvx, "cvxpy"
    t["resolve"] = time.perf_counter() - t1

    w_final = np.clip(w_final, lo, hi)
    w_final = w_final / w_final.sum()
    weights = pd.Series(w_final, index=sub_names).sort_values(ascending=False)
    csub = cov_v[np.ix_(chosen_idx, chosen_idx)]
    vol = float(np.sqrt(w_final @ csub @ w_final))
    er = float(w_final @ mu_v[chosen_idx])
    sharpe = (er - rf) / vol if vol > 0 else 0.0
    expo = {s: float(weights.reindex([x for x in sub_names if sec[x] == s]).sum()) for s in sec_names}
    expo = {k: v for k, v in expo.items() if v > 0}
    if current_weights is not None:
        full_cur = current_weights.reindex(sorted(set(current_weights.index) | set(sub_names))).fillna(0.0)
        full_new = weights.reindex(full_cur.index).fillna(0.0)
        turnover = float(0.5 * (full_new - full_cur).abs().sum())
    else:
        turnover = 1.0
    t["total"] = time.perf_counter() - t0
    if sector_fallback:
        method += "+sector_fallback"
    return OptResult(
        weights=weights,
        sharpe=float(sharpe),
        exp_return=er,
        vol=vol,
        objective=float(score[best]),
        n_subsets=int(masks.shape[0]),
        method=method,
        sector_exposure=expo,
        turnover=turnover,
        timings=t,
        candidates=names,
        top_alternatives=alt_df,
    )
