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

    script_dir = Path(__file__).resolve().parent
    helper_path = Path(args.helper)
    if not helper_path.exists():
        helper_path = script_dir / args.helper

    if args.demo == "auto":
        helper = load_helper_module(helper_path)
        X = generate_random_trajectory(T=args.demo_T, N=args.demo_N, seed=args.demo_seed)
        result = analyze_positions(X, helper, **common_analysis_kwargs(args))
        result["trajectory_path"] = "<auto-generated random demo>"
        title_prefix = "auto demo"
    elif args.demo == "sample":
        if args.sample is None:
            raise ValueError("--demo sample requires --sample sample_trajectory.npy or .npz")
        result = analyze_interval(
            args.sample,
            helper_path,
            key=args.key,
            **common_analysis_kwargs(args),
        )
        title_prefix = "sample demo"
    else:
        if args.trajectory is None:
            raise ValueError("normal mode requires --trajectory, or use --demo auto / --demo sample")
        result = analyze_interval(
            args.trajectory,
            helper_path,
            key=args.key,
            **common_analysis_kwargs(args),
        )
        title_prefix = "data"

    print_summary(result)
    if args.save is not None:
        save_result(result, Path(args.save).expanduser().resolve())
    if not args.no_plot:
        plot_result(result, title_prefix=title_prefix)


if __name__ == "__main__":
    main()
