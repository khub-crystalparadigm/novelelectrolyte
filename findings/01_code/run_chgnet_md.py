"""Run a new seeded CHGNet trajectory. This cannot reproduce a missing original run."""

from argparse import ArgumentParser
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from ase import units
from ase.filters import FrechetCellFilter
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.md.langevin import Langevin
from ase.md.nvtberendsen import NVTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.optimize import FIRE
from chgnet.model import CHGNet
from chgnet.model.dynamics import CHGNetCalculator
import numpy as np
import torch


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cif", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--model", default="MPtrj-efsm")
    parser.add_argument("--ns", type=float, default=2.0)
    parser.add_argument("--equil-ps", type=float, default=50.0)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--thermostat", choices=["berendsen", "langevin"], default="berendsen")
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="50 steps only, with no relaxation or equilibration")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use a CUDA workstation for production or --device cpu for a smoke test.")
    if args.device == "cpu":
        torch.set_num_threads(2)
    if args.ns <= 0 or args.temperature <= 0 or args.equil_ps < 0:
        parser.error("Thermodynamic and simulation inputs must be positive.")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)

    atoms = read(args.cif)
    model = CHGNet.load(model_name=args.model)
    calc = CHGNetCalculator(model=model, use_device=args.device)
    atoms.calc = calc
    if not args.smoke:
        relax = FIRE(FrechetCellFilter(atoms), logfile=str(args.output / "relax.log"))
        if not relax.run(fmax=0.05, steps=400):
            raise RuntimeError("Cell relaxation did not meet the convergence criterion.")
    repeat = np.maximum(1, np.ceil(9.0 / atoms.cell.lengths()).astype(int))
    if args.large:
        li_count = atoms.get_chemical_symbols().count("Li")
        if not li_count:
            raise ValueError("The cell does not contain lithium.")
        repeat[0] = max(2 * repeat[0], int(np.ceil(16 / (li_count * repeat[1] * repeat[2]))))
    atoms = atoms.repeat(tuple(repeat))
    atoms.calc = calc
    write(args.output / "start.cif", atoms)
    MaxwellBoltzmannDistribution(atoms, temperature_K=args.temperature, rng=rng)
    Stationary(atoms)

    dt_fs, tau_fs = 2.0, 100.0
    dt = dt_fs * units.fs
    if args.thermostat == "berendsen":
        dynamics = NVTBerendsen(atoms, dt, temperature_K=args.temperature, taut=tau_fs*units.fs)
    else:
        dynamics = Langevin(atoms, dt, temperature_K=args.temperature,
                            friction=1/(tau_fs*units.fs), rng=rng, fixcm=False)

    equil_steps = 0 if args.smoke else round(args.equil_ps * 1000 / dt_fs)
    steps = 50 if args.smoke else round(args.ns * 1e6 / dt_fs)
    interval = 10 if args.smoke else 100
    dynamics.run(equil_steps)
    start = perf_counter()
    with Trajectory(str(args.output / "production.traj"), "w", atoms) as traj:
        traj.write()

        def save_frame():
            if dynamics.nsteps > equil_steps:
                traj.write()

        if equil_steps % interval:
            raise ValueError("Equilibration steps must align with the production frame interval.")
        dynamics.attach(save_frame, interval=interval)
        dynamics.run(steps)
    metadata = {
        "cif": str(args.cif), "seed": args.seed, "smoke_only": args.smoke,
        "device": args.device, "chgnet": version("chgnet"), "ase": version("ase"),
        "torch": version("torch"), "checkpoint": args.model, "thermostat": args.thermostat,
        "temperature_K": args.temperature, "timestep_fs": dt_fs, "tau_fs": tau_fs,
        "equilibration_steps": equil_steps, "production_steps": steps, "frame_interval": interval,
        "repeat": repeat.tolist(), "n_atoms": len(atoms), "n_li": atoms.get_chemical_symbols().count("Li"),
        "production_wall_seconds": perf_counter() - start,
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
