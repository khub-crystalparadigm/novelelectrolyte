"""Audit recovered Drive trajectories, reproduce the saved fits, and test fixed fit windows."""

from pathlib import Path
import argparse
import json

from ase.geometry import find_mic
from ase.io.trajectory import Trajectory
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.constants import Boltzmann, elementary_charge
from scipy.stats import linregress

from refit_msd import msd

RESULTS = Path(__file__).resolve().parents[1] / "02_results"
INPUT = RESULTS / "drive_md_source"
OUTPUT = RESULTS / "drive_md_refits"
FIXED_WINDOWS = {
    "20–720 ps": (20, 720),
    "20–500 ps": (20, 500),
    "100–720 ps": (100, 720),
}


def load_positions(path, expected_frames):
    with Trajectory(str(path), "r") as trajectory:
        if len(trajectory) != expected_frames:
            raise ValueError(f"{path.name}: expected {expected_frames} archived frames, found {len(trajectory)}")
        first = trajectory[0]
        positions = []
        for frame in trajectory:
            if not np.array_equal(frame.numbers, first.numbers) or not np.allclose(frame.cell, first.cell):
                raise ValueError(f"{path.name}: changed cell or atom identities")
            positions.append(frame.positions.copy())
    positions = np.asarray(positions)
    deltas = np.diff(positions, axis=0).reshape(-1, 3)
    # Chunk the minimum-image calculation to bound temporary allocations for skewed cells.
    for start in range(0, len(deltas), 8192):
        view = deltas[start:start+8192]
        view[:] = find_mic(view, first.cell, pbc=first.pbc)[0]
    unwrapped = np.concatenate((positions[:1], positions[:1] + deltas.reshape(
        len(positions)-1, len(first), 3
    ).cumsum(axis=0)))
    return first, unwrapped


def fit_curve(time, displacement, bounds, conversion):
    lo, hi = bounds
    if time[0] > lo + 1e-8 or time[-1] < hi - 1e-8:
        return None
    subsample = (time >= lo - 1e-8) & (time <= hi + 1e-8)
    if np.count_nonzero(subsample) < 3:
        return None
    fit = linregress(time[subsample], displacement[subsample])
    diffusivity = fit.slope * 1e-4 / 6
    return {
        "start_ps": lo, "end_ps": hi, "n_lags": int(subsample.sum()),
        "D_cm2_s": diffusivity, "sigma_mS_cm": diffusivity * conversion,
        "R2": fit.rvalue**2, "slope_A2_ps": fit.slope, "intercept_A2": fit.intercept,
        "positive_slope": diffusivity > 0,
    }


def pick_trajectory(folder, frames):
    sizes = {}
    for name in ("final.traj", "md.traj"):
        candidate = folder / name
        if candidate.exists():
            with Trajectory(str(candidate)) as trajectory:
                sizes[name] = len(trajectory)
            if sizes[name] == frames:
                return candidate
    raise ValueError(f"{folder.name}: none of the trajectories have {frames} frames: {sizes}")


def process(row):
    folder = INPUT / row.mv_id
    state = json.loads((folder / "md_state.json").read_text(encoding="utf8"))
    temperature_K = state["temperature_K"]
    frame_ps = state["timestep_fs"] * state["trajectory_interval"] / 1000
    if state["completed_steps"] // state["trajectory_interval"] + 1 != row.frames:
        raise ValueError(f"{row.mv_id}: saved run state disagrees with the archived frame count")
    file = pick_trajectory(folder, row.frames)
    atoms, positions = load_positions(file, row.frames)
    li_mask = atoms.numbers == 3
    if int(li_mask.sum()) != row.n_li:
        raise ValueError(f"{row.mv_id}: the trajectory Li count differs from the archived count")
    conversion = 1000 * li_mask.sum() * elementary_charge**2 / (
        atoms.get_volume() * 1e-24 * Boltzmann * temperature_K
    )
    time = np.arange(len(positions)) * frame_ps
    lithium = positions[:, li_mask]
    calculated = msd(lithium)
    framework = msd(positions[:, ~li_mask])
    curves = {"trajectory_all_origins": (time, calculated)}
    if (folder / "msd.csv").exists():
        saved = pd.read_csv(folder / "msd.csv")
        curves["Drive_CSV"] = (saved.iloc[:, 0].to_numpy(), saved.iloc[:, 1].to_numpy())

    archive_bounds = (row.fit_start_ps, row.fit_end_ps)
    windows = {"manuscript_fit": archive_bounds, **FIXED_WINDOWS}
    records = []
    for source, (lag, curve) in curves.items():
        initial = fit_curve(lag, curve, archive_bounds, conversion)
        for window, bounds in windows.items():
            fit = fit_curve(lag, curve, bounds, conversion)
            if fit is None:
                continue
            relative = (
                100 * (fit["sigma_mS_cm"] / initial["sigma_mS_cm"] - 1)
                if initial is not None and initial["sigma_mS_cm"] > 0 else np.nan
            )
            records.append({"mv_id": row.mv_id, "source": source, "window": window,
                            **fit, "change_vs_same_source_manuscript_window_pct": relative})

    block_window = FIXED_WINDOWS["20–500 ps"]
    blocks = []
    for index, block in enumerate(np.array_split(lithium, 2), 1):
        fit = fit_curve(np.arange(len(block))*frame_ps, msd(block), block_window, conversion)
        if fit is not None:
            blocks.append({"mv_id": row.mv_id, "block": index, "frames": len(block), **fit})

    derivative = np.full(len(time), np.nan)
    valid = (time > 0) & (calculated > 0)
    derivative[valid] = np.gradient(np.log(calculated[valid]), np.log(time[valid]))
    pd.DataFrame({
        "lag_ps": time, "Li_MSD_A2": calculated, "framework_MSD_A2": framework,
        "time_origins": len(time) - np.arange(len(time)), "Li_MSD_loglog_slope": derivative,
    }).to_csv(OUTPUT / f"{row.mv_id}_trajectory_msd.csv", index=False)

    reference = 1000 * row.md_sigma_S_cm
    baselines = [val.copy() for val in records if val["window"] == "manuscript_fit"]
    for val in baselines:
        val["reported_sigma_mS_cm"] = reference
        val["reported_R2"] = row.r2
        val["delta_from_reported_sigma_pct"] = 100 * (val["sigma_mS_cm"] / reference - 1)
        val["matches_reported_fit"] = (
            abs(val["delta_from_reported_sigma_pct"]) < 0.15 and abs(val["R2"] - row.r2) < 0.002
        )
    reproduced = next(val for val in baselines if val["source"] == "trajectory_all_origins")
    print(row.mv_id, file.name, len(positions), f'archived-window σ = {reproduced["sigma_mS_cm"]:.6f}',
          "matches paper" if reproduced["matches_reported_fit"] else "does not match paper", flush=True)
    return records, baselines, blocks


def draw_panel(ax, row, trace, baseline):
    t, y = trace
    marker = " ★" if not baseline["matches_reported_fit"] else ""
    ax.plot(t, y, color="#245879", lw=1.5)
    lo, hi = baseline["start_ps"], baseline["end_ps"]
    ax.axvspan(lo, hi, color="#e89642", alpha=0.18)
    fit_t = np.array([lo, hi])
    ax.plot(fit_t, baseline["slope_A2_ps"]*fit_t+baseline["intercept_A2"], color="#ac5018", lw=1.4)
    ax.set_xlim(0, t[-1])
    ax.set_xticks(np.linspace(0, t[-1], 5))
    ax.set_title(f"{row.mv_id}{marker}", loc="left", fontsize=11)


def draw_figures(accepted):
    archives = pd.read_csv(OUTPUT / "manuscript_fit_comparison.csv")
    baselines = archives[archives.source == "trajectory_all_origins"].set_index("mv_id")
    fig, axes = plt.subplots(3, 2, figsize=(7.0, 7.6), layout="constrained", sharex=True)
    for ax, row in zip(axes.flat, accepted.itertuples(index=False)):
        data = pd.read_csv(OUTPUT / f"{row.mv_id}_trajectory_msd.csv")
        trace = data.lag_ps.to_numpy(), data.Li_MSD_A2.to_numpy()
        baseline = baselines.loc[row.mv_id]
        draw_panel(ax, row, trace, baseline)
        if row.mv_id == "mv-24017966":
            fig_lead, ax_lead = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
            draw_panel(ax_lead, row, trace, baseline)
            ax_lead.set(xlabel="Lag time (ps)", ylabel="Lithium MSD (Å²)")
            ax_lead.text(0.04, 0.93, "20–720 ps reference interval", transform=ax_lead.transAxes, va="top")
            fig_lead.savefig(OUTPUT / "mv-24017966_MSD_regenerated.png", dpi=350)
            plt.close(fig_lead)
    fig.supxlabel("Lag time (ps)", fontsize=11)
    fig.supylabel("Lithium MSD (Å²)", fontsize=11)
    fig.savefig(OUTPUT / "six_recovered_MSD_curves.png", dpi=350)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots-only", action="store_true", help="Redraw from existing calculated CSVs")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    archive = pd.read_csv(RESULTS / "candidate_transport_checks.csv")
    accepted = archive[archive.md_quality == "RELIABLE"].sort_values("md_sigma_S_cm", ascending=False)
    if not args.plots_only:
        all_fits, baselines, blocks = [], [], []
        for row in accepted.itertuples(index=False):
            fits, original, block = process(row)
            all_fits.extend(fits)
            baselines.extend(original)
            blocks.extend(block)
        pd.DataFrame(all_fits).to_csv(OUTPUT / "fixed_window_fits.csv", index=False)
        pd.DataFrame(baselines).to_csv(OUTPUT / "manuscript_fit_comparison.csv", index=False)
        pd.DataFrame(blocks).to_csv(OUTPUT / "two_block_diagnostics.csv", index=False)
    draw_figures(accepted)


if __name__ == "__main__":
    main()
