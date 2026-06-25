#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core functions for interval-based flight-length distribution analysis.

The original Bayesian/power-law script is loaded as a helper module for
trajectory geometry and flight extraction.  This file contains only the small
calculation core: load trajectory, select interval, make flights, fit models.

Trajectory array shape: (T, 2, N)
Supported files: .npy or .npz
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize

EPS = 1e-12


def load_helper_module(helper_path: str | Path):
    """Load the original helper script, e.g. Baysian_power_law_test_with_cutoff(2).py."""
    helper_path = Path(helper_path).expanduser().resolve()
    if not helper_path.exists():
        raise FileNotFoundError(f"helper module not found: {helper_path}")
    spec = importlib.util.spec_from_file_location("bayesian_power_law_helper", helper_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not import helper module: {helper_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_positions(X: np.ndarray) -> None:
    if X.ndim != 3 or X.shape[1] != 2:
        raise ValueError(f"Expected trajectory shape (T, 2, N), got {X.shape}")


def load_positions(path: str | Path, key: str = "pos") -> np.ndarray:
    """Load positions from .npy or .npz."""
    path = Path(path).expanduser().resolve()
    data = np.load(path, allow_pickle=False)
    if isinstance(data, np.lib.npyio.NpzFile):
        if key not in data.files:
            raise KeyError(f"key '{key}' not found in {path}; available keys: {data.files}")
        X = data[key]
    else:
        X = data
    X = np.asarray(X, dtype=float)
    validate_positions(X)
    return X


def finite_positive(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x) & (x > 0)]


def _quantile_mask(values: np.ndarray, q: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.ones_like(values, dtype=bool)
    return values >= np.quantile(finite, q)


def make_series(
    X: np.ndarray,
    helper,
    series_type: str = "com",
    individual: Optional[int] = None,
    milling_q: float = 0.8,
    schooling_q: float = 0.8,
) -> np.ndarray:
    """Convert interval trajectory into a scalar step-length series."""
    validate_positions(X)
    cx, cy = helper.center_of_mass_trajectory(X)
    if series_type == "com":
        return helper.center_step_lengths(cx, cy)

    if individual is None:
        raise ValueError("--individual is required for non-COM series types")
    ind = int(individual)
    if not (0 <= ind < X.shape[2]):
        raise IndexError(f"individual index {ind} is out of range for N={X.shape[2]}")

    rx, ry = helper.relative_positions(X, cx, cy)
    abs_v_rad, abs_v_tan, abs_v, Lz = helper.decompose_rad_tan(rx, ry)
    P = helper.polarization_series(X)

    if series_type == "individual_tot":
        return abs_v[:, ind]
    if series_type == "milling_rad":
        return abs_v_rad[_quantile_mask(np.abs(Lz), milling_q), ind]
    if series_type == "milling_tan":
        return abs_v_tan[_quantile_mask(np.abs(Lz), milling_q), ind]
    if series_type == "schooling_tot":
        return abs_v[_quantile_mask(P, schooling_q), ind]
    raise ValueError(f"unknown series_type: {series_type}")


def make_flights(
    series: np.ndarray,
    helper,
    threshold_mode: str = "quantile",
    threshold_q: float = 0.8,
    threshold_value: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    threshold = helper.make_threshold(series, mode=threshold_mode, q=threshold_q, value=threshold_value)
    flights = helper.flight_lengths_from_series(series, threshold)
    return finite_positive(flights), float(threshold)


def _trunc_norm(alpha: float, xc: float, xmin: float) -> float:
    val, _ = quad(
        lambda t: (t ** (-alpha)) * np.exp(-t / xc),
        xmin,
        np.inf,
        epsabs=1e-10,
        epsrel=1e-8,
        limit=200,
    )
    return float(val)


def fit_truncated_power_law_given_xmin(x: np.ndarray, xmin: float) -> Optional[Dict[str, Any]]:
    """Fit p(x) = C x^(-alpha) exp(-x/xc), x >= xmin."""
    tail = x[x >= xmin]
    n = int(tail.size)
    if n < 5:
        return None
    mean_tail = max(float(np.mean(tail)), EPS)

    def nll(theta):
        alpha, log_xc = theta
        xc = float(np.exp(log_xc))
        if not np.isfinite(alpha) or not np.isfinite(xc) or xc <= 0:
            return np.inf
        Z = _trunc_norm(alpha, xc, xmin)
        if not np.isfinite(Z) or Z <= 0:
            return np.inf
        loglik = -alpha * np.sum(np.log(tail)) - np.sum(tail) / xc - n * np.log(Z)
        return -float(loglik)

    starts = [
        (1.2, np.log(mean_tail)),
        (1.8, np.log(mean_tail)),
        (2.5, np.log(mean_tail * 2.0)),
        (0.5, np.log(mean_tail)),
    ]
    best = None
    for start in starts:
        res = minimize(nll, start, method="Nelder-Mead", options={"maxiter": 3000})
        if res.success and np.isfinite(res.fun) and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        return None

    alpha, log_xc = best.x
    xc = float(np.exp(log_xc))
    loglik = -float(best.fun)
    k = 3
    return {
        "model": "truncated_power_law",
        "xmin": float(xmin),
        "alpha": float(alpha),
        "xc": xc,
        "loglik": loglik,
        "aic": 2 * k - 2 * loglik,
        "bic": k * np.log(n) - 2 * loglik,
        "n_used": n,
    }


def fit_shifted_exponential_given_xmin(x: np.ndarray, xmin: float) -> Optional[Dict[str, Any]]:
    """Fit p(x) = lambda exp[-lambda (x - xmin)], x >= xmin."""
    tail = x[x >= xmin]
    n = int(tail.size)
    if n < 5:
        return None
    shifted = tail - xmin
    mean_shift = float(np.mean(shifted))
    if mean_shift <= 0 or not np.isfinite(mean_shift):
        return None
    lam = 1.0 / mean_shift
    loglik = n * np.log(lam) - lam * np.sum(shifted)
    k = 2
    return {
        "model": "shifted_exponential",
        "xmin": float(xmin),
        "lambda": float(lam),
        "alpha": float(lam),
        "xc": np.nan,
        "loglik": float(loglik),
        "aic": 2 * k - 2 * float(loglik),
        "bic": k * np.log(n) - 2 * float(loglik),
        "n_used": n,
    }


def ccdf_truncated(grid: np.ndarray, xmin: float, alpha: float, xc: float) -> Optional[np.ndarray]:
    grid = np.asarray(grid, dtype=float)
    pdf = np.zeros_like(grid, dtype=float)
    m = grid >= xmin
    pdf[m] = (grid[m] ** (-alpha)) * np.exp(-grid[m] / xc)
    area = np.trapz(pdf, grid)
    if not np.isfinite(area) or area <= 0:
        return None
    pdf /= area
    surv = np.zeros_like(grid)
    dx = np.diff(grid)
    for i in range(len(grid) - 2, -1, -1):
        surv[i] = surv[i + 1] + 0.5 * (pdf[i] + pdf[i + 1]) * dx[i]
    return surv


def _ks_distance(x: np.ndarray, params: Dict[str, Any], model: str) -> float:
    tail = np.sort(x[x >= params["xmin"]])
    n = tail.size
    if n < 5:
        return np.inf
    emp_cdf = np.arange(1, n + 1) / n
    if model == "truncated_power_law":
        grid = np.linspace(params["xmin"], max(tail[-1], params["xmin"] * 1.01), 2500)
        surv = ccdf_truncated(grid, params["xmin"], params["alpha"], params["xc"])
        if surv is None:
            return np.inf
        model_cdf = 1.0 - np.interp(tail, grid, surv)
    elif model == "shifted_exponential":
        model_cdf = 1.0 - np.exp(-params["lambda"] * np.maximum(tail - params["xmin"], 0.0))
    else:
        raise ValueError(model)
    return float(np.max(np.abs(emp_cdf - model_cdf)))


def candidate_xmins(x: np.ndarray, max_xmins: int = 30, min_tail: int = 10) -> np.ndarray:
    x = np.sort(finite_positive(x))
    if x.size < min_tail:
        return np.array([], dtype=float)
    usable = x[: max(1, x.size - min_tail + 1)]
    if usable.size <= max_xmins:
        return np.unique(usable)
    idx = np.linspace(0, usable.size - 1, max_xmins).astype(int)
    return np.unique(usable[idx])


def fit_models(flights: np.ndarray, max_xmins: int = 30, min_tail: int = 10) -> Dict[str, Any]:
    """Fit both models and compare them by AIC."""
    x = finite_positive(flights)
    if x.size < min_tail:
        raise RuntimeError(f"Only {x.size} flights found; need at least min_tail={min_tail}.")

    trunc_results = []
    exp_results = []
    for xmin in candidate_xmins(x, max_xmins=max_xmins, min_tail=min_tail):
        tr = fit_truncated_power_law_given_xmin(x, xmin)
        if tr is not None:
            tr["ks_D"] = _ks_distance(x, tr, "truncated_power_law")
            trunc_results.append(tr)
        ex = fit_shifted_exponential_given_xmin(x, xmin)
        if ex is not None:
            ex["ks_D"] = _ks_distance(x, ex, "shifted_exponential")
            exp_results.append(ex)

    if not trunc_results or not exp_results:
        raise RuntimeError("Fitting failed. Try a longer interval or lower threshold.")

    truncated = sorted(trunc_results, key=lambda r: (r["ks_D"], r["aic"]))[0]
    exponential = sorted(exp_results, key=lambda r: (r["ks_D"], r["aic"]))[0]

    delta_aic = float(truncated["aic"] - exponential["aic"])
    if delta_aic < -2:
        judgment = "truncated_power_law_preferred"
    elif delta_aic > 2:
        judgment = "shifted_exponential_preferred"
    else:
        judgment = "inconclusive"

    return {
        "judgment": judgment,
        "delta_aic_trunc_minus_exp": delta_aic,
        "truncated": truncated,
        "shifted_exponential": exponential,
    }


def analyze_positions(
    X_all: np.ndarray,
    helper,
    start: int = 0,
    end: Optional[int] = None,
    series_type: str = "com",
    individual: Optional[int] = None,
    threshold_mode: str = "quantile",
    threshold_q: float = 0.8,
    threshold_value: Optional[float] = None,
    milling_q: float = 0.8,
    schooling_q: float = 0.8,
    max_xmins: int = 30,
    min_tail: int = 10,
    keep_arrays: bool = False,
) -> Dict[str, Any]:
    """Analyze an already loaded trajectory array."""
    validate_positions(X_all)
    X = X_all[start:end]
    if X.shape[0] < 3:
        raise ValueError(f"Selected interval is too short: shape={X.shape}")
    series = make_series(X, helper, series_type, individual, milling_q, schooling_q)
    flights, threshold = make_flights(series, helper, threshold_mode, threshold_q, threshold_value)
    fit = fit_models(flights, max_xmins=max_xmins, min_tail=min_tail)
    tr = fit["truncated"]
    ex = fit["shifted_exponential"]
    out = {
        "trajectory_shape": tuple(X_all.shape),
        "interval_start": int(start),
        "interval_end": None if end is None else int(end),
        "interval_shape": tuple(X.shape),
        "series_type": series_type,
        "individual": individual,
        "threshold": float(threshold),
        "flight_count": int(flights.size),
        "judgment": fit["judgment"],
        "delta_aic_trunc_minus_exp": fit["delta_aic_trunc_minus_exp"],
        "truncated_alpha": tr["alpha"],
        "truncated_xc": tr["xc"],
        "truncated_xmin": tr["xmin"],
        "truncated_aic": tr["aic"],
        "truncated_bic": tr["bic"],
        "truncated_ks_D": tr["ks_D"],
        "truncated_n_used": tr["n_used"],
        "exp_lambda": ex["lambda"],
        "exp_xmin": ex["xmin"],
        "exp_aic": ex["aic"],
        "exp_bic": ex["bic"],
        "exp_ks_D": ex["ks_D"],
        "exp_n_used": ex["n_used"],
    }
    if keep_arrays:
        out["_interval_positions"] = X
        out["_series"] = series
        out["_flights"] = flights
        out["_fit_full"] = fit
    return out


def analyze_interval(
    trajectory_path: str | Path,
    helper_path: str | Path,
    key: str = "pos",
    start: int = 0,
    end: Optional[int] = None,
    series_type: str = "com",
    individual: Optional[int] = None,
    threshold_mode: str = "quantile",
    threshold_q: float = 0.8,
    threshold_value: Optional[float] = None,
    milling_q: float = 0.8,
    schooling_q: float = 0.8,
    max_xmins: int = 30,
    min_tail: int = 10,
    keep_arrays: bool = False,
) -> Dict[str, Any]:
    """Complete calculation from trajectory file to model-comparison result."""
    helper = load_helper_module(helper_path)
    X_all = load_positions(trajectory_path, key=key)
    result = analyze_positions(
        X_all,
        helper,
        start=start,
        end=end,
        series_type=series_type,
        individual=individual,
        threshold_mode=threshold_mode,
        threshold_q=threshold_q,
        threshold_value=threshold_value,
        milling_q=milling_q,
        schooling_q=schooling_q,
        max_xmins=max_xmins,
        min_tail=min_tail,
        keep_arrays=keep_arrays,
    )
    result["trajectory_path"] = str(trajectory_path)
    return result
