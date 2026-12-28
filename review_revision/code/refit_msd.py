"""Measure lag-dependent Li MSD and fit fixed windows from a supplied ASE trajectory."""

from argparse import ArgumentParser
import json
from pathlib import Path

from ase.geometry import find_mic
from ase.io.trajectory import Trajectory
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.constants import Boltzmann, elementary_charge
from scipy.fft import irfft, next_fast_len, rfft
from scipy.stats import linregress


def msd(positions):
    """Average squared displacement over particles and all valid time origins."""
    pos = (positions - positions[0]).reshape(len(positions), -1)
    n = len(pos)
    squared = np.sum(pos * pos, axis=1)
    prefix = np.concatenate(([0], np.cumsum(squared)))
    fft_size = next_fast_len(2*n)
    f = rfft(pos, n=fft_size, axis=0)
    cross = irfft(np.sum(f * f.conj(), axis=1), n=fft_size)[:n]
    lag = np.arange(n)
    sums = prefix[n-lag] + prefix[n] - prefix[lag] - 2*cross
    return np.maximum(0, sums / ((n-lag) * positions.shape[1]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame-ps", type=float, required=True)
    parser.add_argument("--temperature", type=float, default=300)
    parser.add_argument("--published-window", type=float, nargs=2,
                        metavar=("START_PS", "STOP_PS"))
    parser.add_argument("--blocks", type=int, default=0,
                        help="Disjoint blocks for descriptive fit variability")
    parser.add_argument("--hop-length-A", type=float,
                        help="Independently determined mean neighboring Li-site separation")
    args = parser.parse_args()
    if args.frame_ps <= 0 or args.temperature <= 0:
        parser.error("The saved frame interval and temperature must be positive.")
    if args.blocks < 0 or args.blocks == 1 or (args.hop_length_A is not None and args.hop_length_A <= 0):
        parser.error("Use at least two blocks or omit --blocks, and supply a positive hop length if known.")

    with Trajectory(str(args.trajectory), "r") as traj:
        first = traj[0]
        li = first.numbers == 3
        if not li.any():
            parser.error("No lithium atoms in trajectory.")
        frames = []
        for atom_frame in traj:
            if not np.array_equal(atom_frame.numbers, first.numbers) or not np.allclose(atom_frame.cell, first.cell):
                parser.error("The supported input uses fixed cell and atom ordering.")
            frames.append(atom_frame.positions.copy())
    frames = np.array(frames)
    delta = np.diff(frames, axis=0)
    mapped, _ = find_mic(delta.reshape(-1, 3), first.cell, pbc=first.pbc)
    unwrapped = np.concatenate((frames[:1], frames[:1] + mapped.reshape(delta.shape).cumsum(axis=0)))
    times = np.arange(len(frames)) * args.frame_ps
    values = msd(unwrapped[:, li])
    host = msd(unwrapped[:, ~li])
    coefficient = (
        li.sum() * elementary_charge**2 / (first.get_volume()*1e-24 * Boltzmann * args.temperature)
    )
    windows = {"20–720": (20, 720), "20–500": (20, 500), "100–720": (100, 720)}
    if args.published_window is not None:
        windows["Published"] = tuple(args.published_window)
    for label, (lo, hi) in windows.items():
        if not 0 <= lo < hi <= times[-1] + 1e-8:
            parser.error(f"Window {label} exceeds the trajectory duration.")

    args.output.mkdir(parents=True, exist_ok=False)
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    ax.plot(times, values, lw=1.5, label="Li self MSD")
    rows = []
    for label, (lo, hi) in windows.items():
        mask = (times >= lo-1e-8) & (times <= hi+1e-8)
        fit = linregress(times[mask], values[mask])
        diffusion = fit.slope * 1e-4 / 6
        rows.append({"window": label, "start_ps": lo, "end_ps": hi, "D_cm2_s": diffusion,
                     "sigma_S_cm": coefficient*diffusion, "R2": fit.rvalue**2,
                     "origins_at_max_lag": len(times) - np.flatnonzero(mask)[-1],
                     "positive_diffusion": bool(diffusion > 0)})
        ax.plot(times[mask], fit.intercept + fit.slope*times[mask], "--", label=label)
    results = pd.DataFrame(rows)
    baseline = results.iloc[0]["sigma_S_cm"]
    if baseline > 0:
        results["sigma_change_vs_20_720_pct"] = 100 * (results["sigma_S_cm"] / baseline - 1)
    # Log–log slope is descriptive. Adjacent lag estimates are correlated.
    log_slope = np.full(len(times), np.nan)
    valid = (times > 0) & (values > 0)
    if valid.sum() > 1:
        log_slope[valid] = np.gradient(np.log(values[valid]), np.log(times[valid]))
    pd.DataFrame({"lag_ps": times, "li_msd_A2": values, "framework_msd_A2": host,
                  "log_log_slope": log_slope, "time_origins": len(times)-np.arange(len(times))
                  }).to_csv(args.output / "msd.csv", index=False)
    results.to_csv(args.output / "fixed_windows.csv", index=False)
    if args.blocks:
        block_results = []
        for block_number, block in enumerate(np.array_split(unwrapped[:, li], args.blocks)):
            lags = np.arange(len(block))*args.frame_ps
            if len(lags) < 3:
                continue
            block_msd = msd(block)
            for label, (lo, hi) in windows.items():
                mask = (lags >= lo-1e-8) & (lags <= hi+1e-8)
                if hi > lags[-1] + 1e-8 or mask.sum() < 3:
                    continue
                fit = linregress(lags[mask], block_msd[mask])
                block_results.append({"block": block_number, "window": label,
                                      "D_cm2_s": fit.slope*1e-4/6, "R2": fit.rvalue**2})
        block_fits = pd.DataFrame(block_results, columns=["block", "window", "D_cm2_s", "R2"])
        block_fits.to_csv(args.output / "block_fits.csv", index=False)
        block_fits.groupby("window").D_cm2_s.agg(["count", "mean", "std"]).to_csv(
            args.output / "block_fit_variability.csv"
        )
    if args.hop_length_A is not None:
        hops = float(values.max() * li.sum() / args.hop_length_A**2)
        heuristic = 3.43 / np.sqrt(hops) + 0.04 if hops > 0 else None
        (args.output / "he_2018_hop_diagnostic.json").write_text(json.dumps({
            "mean_neighboring_Li_site_distance_A": args.hop_length_A,
            "effective_hops_eq_9": hops,
            "empirical_relative_sd_eq_8": heuristic,
            "interpretation": "Literature calibration diagnostic. Validate transferability using replicates.",
        }, indent=2), encoding="utf-8")
    ax.set(xlabel="Lag time (ps)", ylabel="Li mean-squared displacement (Å²)")
    ax.legend(frameon=False)
    fig.savefig(args.output / "msd.png", dpi=350)


if __name__ == "__main__":
    main()
