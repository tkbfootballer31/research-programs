#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze one trajectory interval with optional demos.

Default mode:
  analyze a user-provided .npy/.npz trajectory, print numerical results,
  and show figures with plt.show(). No files are saved unless --save is used.

Demo modes:
  --demo auto    : generate a random sample trajectory automatically
  --demo sample  : analyze a sample file you already have (--sample PATH)

The original Baysian_power_law_test_with_cutoff(2).py is used as a helper module
for trajectory geometry and flight extraction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from powerlaw_interval_core import (
    analyze_interval,
    analyze_positions,
    load_helper_module,
    load_positions,
    ccdf_truncated,
)

DEFAULT_HELPER = "Baysian_power_law_test_with_cutoff.py"


class BasicPowerlawHelper:
    """Fallback helper for COM-based analysis when the original helper is absent."""

    @staticmethod
    def center_of_mass_trajectory(X: np.ndarray):
        return X[:, 0, :].mean(axis=1), X[:, 1, :].mean(axis=1)

    @staticmethod
    def center_step_lengths(cx: np.ndarray, cy: np.ndarray):
        return np.hypot(np.diff(cx), np.diff(cy))

    @staticmethod
    def make_threshold(series, mode: str = "quantile", q: float = 0.8, value=None):
        series = np.asarray(series, dtype=float)
        finite = series[np.isfinite(series)]
        if finite.size == 0:
            raise ValueError("series contains no finite values")
        if mode == "value":
            if value is None:
                raise ValueError("threshold_value is required when threshold_mode='value'")
            return float(value)
        if mode == "quantile":
            return float(np.quantile(finite, q))
        raise ValueError(f"unknown threshold mode: {mode}")

    @staticmethod
    def flight_lengths_from_series(series, threshold):
        flights = []
        current = 0.0
        for value in np.asarray(series, dtype=float):
            if np.isfinite(value) and value >= threshold:
                current += float(value)
            elif current > 0.0:
                flights.append(current)
                current = 0.0
        if current > 0.0:
            flights.append(current)
        return np.asarray(flights, dtype=float)

    @staticmethod
    def relative_positions(X: np.ndarray, cx: np.ndarray, cy: np.ndarray):
        return X[:, 0, :] - cx[:, None], X[:, 1, :] - cy[:, None]

    @staticmethod
    def decompose_rad_tan(rx: np.ndarray, ry: np.ndarray):
        vx = np.diff(rx, axis=0)
        vy = np.diff(ry, axis=0)
        r0x = rx[:-1]
        r0y = ry[:-1]
        rnorm = np.maximum(np.hypot(r0x, r0y), 1e-12)
        ux = r0x / rnorm
        uy = r0y / rnorm
        v_rad = vx * ux + vy * uy
        v_tan = -vx * uy + vy * ux
        abs_v_rad = np.abs(v_rad)
        abs_v_tan = np.abs(v_tan)
        abs_v = np.hypot(vx, vy)
        lz = np.nanmean(r0x * vy - r0y * vx, axis=1)
        return abs_v_rad, abs_v_tan, abs_v, lz

    @staticmethod
    def polarization_series(X: np.ndarray):
        vx = np.diff(X[:, 0, :], axis=0)
        vy = np.diff(X[:, 1, :], axis=0)
        speed = np.maximum(np.hypot(vx, vy), 1e-12)
        ux = vx / speed
        uy = vy / speed
        return np.hypot(np.nanmean(ux, axis=1), np.nanmean(uy, axis=1))


def resolve_helper_path(helper: str | Path = DEFAULT_HELPER) -> Path:
    script_dir = Path(__file__).resolve().parent
    helper_path = Path(helper)
    if not helper_path.exists():
        helper_path = script_dir / helper_path
    return helper_path


def load_analysis_helper(helper: str | Path = DEFAULT_HELPER):
    helper_path = resolve_helper_path(helper)
    if helper_path.exists():
        return load_helper_module(helper_path)
    return BasicPowerlawHelper()


def analyze_trajectory_array(
    positions: np.ndarray,
    helper: str | Path = DEFAULT_HELPER,
    start: int = 0,
    end: int | None = None,
    series_type: str = "com",
    individual: int | None = None,
    threshold_mode: str = "quantile",
    threshold_q: float = 0.8,
    threshold_value: float | None = None,
    milling_q: float = 0.8,
    schooling_q: float = 0.8,
    max_xmins: int = 30,
    min_tail: int = 10,
    keep_arrays: bool = False,
) -> dict:
    """Analyze an in-memory trajectory array shaped (T, 2, N)."""
    X = np.asarray(positions, dtype=float)
    if X.ndim != 3 or X.shape[1] != 2:
        raise ValueError(f"positions must have shape (T, 2, N), got {X.shape}")
    if X.shape[0] < 3:
        raise ValueError(f"positions must contain at least 3 time points, got {X.shape[0]}")
    if X.shape[2] < 1:
        raise ValueError("positions must contain at least one individual")
    if not np.all(np.isfinite(X)):
        raise ValueError("positions must not contain NaN or infinite values")

    helper_module = load_analysis_helper(helper)
    result = analyze_positions(
        X,
        helper_module,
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
    result["time_length"] = int(X.shape[0])
    result["degrees_of_freedom"] = int(X.shape[1])
    result["num_fish"] = int(X.shape[2])
    return result


def generate_random_trajectory(T: int = 3000, N: int = 20, seed: int = 0) -> np.ndarray:
    """Generate a simple random group trajectory, shape (T, 2, N)."""
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=T - 1)
    is_large = rng.random(T - 1) < 0.08
    steps = np.where(
        is_large,
        rng.pareto(1.7, size=T - 1) + 1.0,
        rng.exponential(0.35, size=T - 1),
    )
    steps = np.clip(steps, 0.0, 12.0)
    com_inc = np.column_stack([steps * np.cos(angles), steps * np.sin(angles)])
    com = np.vstack([np.zeros((1, 2)), np.cumsum(com_inc, axis=0)])

    offsets = np.zeros((T, 2, N), dtype=float)
    offsets[0] = rng.normal(scale=1.0, size=(2, N))
    for t in range(1, T):
        offsets[t] = 0.96 * offsets[t - 1] + rng.normal(scale=0.12, size=(2, N))
    return (com[:, :, None] + offsets).astype(float)


def empirical_ccdf(x: np.ndarray):
    x = np.sort(np.asarray(x, dtype=float))
    x = x[np.isfinite(x) & (x > 0)]
    if x.size == 0:
        return None, None
    y = 1.0 - np.arange(1, x.size + 1) / x.size
    y = np.maximum(y, 1.0 / x.size)
    return x, y


def public_result(result: dict) -> dict:
    return {k: v for k, v in result.items() if not k.startswith("_")}


def print_summary(result: dict) -> None:
    r = public_result(result)
    print("\n=== interval power-law analysis ===")
    for key in [
        "trajectory_path",
        "trajectory_shape",
        "interval_start",
        "interval_end",
        "interval_shape",
        "series_type",
        "individual",
        "threshold",
        "flight_count",
        "judgment",
        "delta_aic_trunc_minus_exp",
        "truncated_alpha",
        "truncated_xc",
        "truncated_xmin",
        "truncated_aic",
        "truncated_ks_D",
        "exp_lambda",
        "exp_xmin",
        "exp_aic",
        "exp_ks_D",
    ]:
        if key in r:
            print(f"{key}: {r[key]}")
    print("\nrule of thumb:")
    print("  delta_aic_trunc_minus_exp < -2  -> truncated power law preferred")
    print("  delta_aic_trunc_minus_exp >  2  -> shifted exponential preferred")
    print("  otherwise                       -> inconclusive")


def save_result(result: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    cleaned = public_result(result)
    if output.suffix.lower() == ".json":
        output.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        pd.DataFrame([cleaned]).to_csv(output, index=False)
    print(f"saved: {output}")


def plot_result(result: dict, title_prefix: str = "") -> None:
    """Show trajectory, scalar series, and CCDF fit figures."""
    if not all(k in result for k in ["_interval_positions", "_series", "_flights", "_fit_full"]):
        raise ValueError("result must be created with keep_arrays=True to plot")

    X = result["_interval_positions"]
    series = result["_series"]
    flights = result["_flights"]
    fit = result["_fit_full"]
    threshold = result["threshold"]
    prefix = (title_prefix + " ").strip()

    cx = X[:, 0, :].mean(axis=1)
    cy = X[:, 1, :].mean(axis=1)
    plt.figure(figsize=(6, 6))
    plt.plot(cx, cy, lw=1.0)
    plt.scatter(cx[0], cy[0], s=35, label="start")
    plt.scatter(cx[-1], cy[-1], s=35, label="end")
    plt.axis("equal")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"{prefix}COM trajectory")
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(series, lw=0.8, label="series")
    plt.axhline(threshold, ls="--", lw=1.0, label=f"threshold={threshold:.4g}")
    plt.xlabel("time")
    plt.ylabel("step length")
    plt.title(f"{prefix}step-length series")
    plt.legend()
    plt.tight_layout()
    plt.show()

    x_emp, y_emp = empirical_ccdf(flights)
    if x_emp is None:
        return

    tr = fit["truncated"]
    ex = fit["shifted_exponential"]
    xmin = min(tr["xmin"], ex["xmin"])
    xmax = max(float(np.max(x_emp)), xmin * 1.2)
    grid = np.logspace(np.log10(max(xmin, 1e-12)), np.log10(xmax), 300)

    plt.figure(figsize=(6, 4))
    plt.loglog(x_emp, y_emp, "o", ms=3, label="empirical")

    idx0 = np.searchsorted(x_emp, tr["xmin"], side="left")
    S0 = float(y_emp[idx0] if idx0 < len(y_emp) else y_emp[-1])
    y_tr = ccdf_truncated(grid, tr["xmin"], tr["alpha"], tr["xc"])
    if y_tr is not None:
        plt.loglog(grid, S0 * y_tr, "-", lw=2, label="truncated power law")

    idx0 = np.searchsorted(x_emp, ex["xmin"], side="left")
    S0 = float(y_emp[idx0] if idx0 < len(y_emp) else y_emp[-1])
    y_ex = np.exp(-ex["lambda"] * np.maximum(grid - ex["xmin"], 0.0))
    y_ex[grid < ex["xmin"]] = 1.0
    plt.loglog(grid, S0 * y_ex, "--", lw=2, label="shifted exponential")

    plt.axvline(tr["xmin"], ls=":", lw=1.0, label=f"trunc xmin={tr['xmin']:.3g}")
    plt.axvline(ex["xmin"], ls=":", lw=1.0, label=f"exp xmin={ex['xmin']:.3g}")
    plt.xlabel("flight length")
    plt.ylabel("P(X >= x)")
    plt.title(
        f"{prefix}CCDF fits: {result['judgment']}\n"
        f"deltaAIC={result['delta_aic_trunc_minus_exp']:.3g}, "
        f"alpha={result['truncated_alpha']:.3g}"
    )
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def common_analysis_kwargs(args) -> dict:
    return dict(
        start=args.start,
        end=args.end,
        series_type=args.series_type,
        individual=args.individual,
        threshold_mode=args.threshold_mode,
        threshold_q=args.threshold_q,
        threshold_value=args.threshold_value,
        milling_q=args.milling_q,
        schooling_q=args.schooling_q,
        max_xmins=args.max_xmins,
        min_tail=args.min_tail,
        keep_arrays=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", default=None, help="trajectory .npy or .npz file; shape must be (T,2,N)")
    parser.add_argument("--key", default="pos", help="key for .npz input; ignored for .npy")
    parser.add_argument("--helper", default=DEFAULT_HELPER, help="path to original helper script")
    parser.add_argument("--start", type=int, default=0, help="start frame, inclusive")
    parser.add_argument("--end", type=int, default=None, help="end frame, exclusive")
    parser.add_argument(
        "--series-type",
        default="com",
        choices=["com", "individual_tot", "milling_rad", "milling_tan", "schooling_tot"],
    )
    parser.add_argument("--individual", type=int, default=None, help="individual index for non-COM series")
    parser.add_argument("--threshold-mode", default="quantile", choices=["quantile", "value"])
    parser.add_argument("--threshold-q", type=float, default=0.8)
    parser.add_argument("--threshold-value", type=float, default=None)
    parser.add_argument("--milling-q", type=float, default=0.8)
    parser.add_argument("--schooling-q", type=float, default=0.8)
    parser.add_argument("--max-xmins", type=int, default=30)
    parser.add_argument("--min-tail", type=int, default=10)

    parser.add_argument(
        "--demo",
        choices=["auto", "sample"],
        default=None,
        help="auto: generate random data; sample: analyze --sample file",
    )
    parser.add_argument("--sample", default=None, help="sample .npy/.npz file used with --demo sample")
    parser.add_argument("--demo-T", type=int, default=3000, help="frames for --demo auto")
    parser.add_argument("--demo-N", type=int, default=20, help="individuals for --demo auto")
    parser.add_argument("--demo-seed", type=int, default=0, help="random seed for --demo auto")

    parser.add_argument("--no-plot", action="store_true", help="do not call plt.show()")
    parser.add_argument("--save", default=None, help="optional result file (.csv or .json); default is no output file")
    args = parser.parse_args()

    helper_path = resolve_helper_path(args.helper)

    if args.demo == "auto":
        helper = load_analysis_helper(helper_path)
        X = generate_random_trajectory(T=args.demo_T, N=args.demo_N, seed=args.demo_seed)
        result = analyze_positions(X, helper, **common_analysis_kwargs(args))
        result["trajectory_path"] = "<auto-generated random demo>"
        title_prefix = "auto demo"
    elif args.demo == "sample":
        if args.sample is None:
            raise ValueError("--demo sample requires --sample sample_trajectory.npy or .npz")
        helper = load_analysis_helper(helper_path)
        X = load_positions(args.sample, key=args.key)
        result = analyze_positions(X, helper, **common_analysis_kwargs(args))
        result["trajectory_path"] = args.sample
        title_prefix = "sample demo"
    else:
        if args.trajectory is None:
            raise ValueError("normal mode requires --trajectory, or use --demo auto / --demo sample")
        helper = load_analysis_helper(helper_path)
        X = load_positions(args.trajectory, key=args.key)
        result = analyze_positions(X, helper, **common_analysis_kwargs(args))
        result["trajectory_path"] = args.trajectory
        title_prefix = "data"

    print_summary(result)
    if args.save is not None:
        save_result(result, Path(args.save).expanduser().resolve())
    if not args.no_plot:
        plot_result(result, title_prefix=title_prefix)


if __name__ == "__main__":
    main()
