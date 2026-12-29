"""Run or resume BVlain percolation-barrier calculations from the packaged CIFs."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from bvlain import Lain
from pymatgen.core import Structure

ROOT = Path(__file__).resolve().parent
CIF_DIR = ROOT / "stage3_cifs"
CHARGES_FILE = ROOT / "oxidation_state_guesses.json"


def calculate(task):
    material_id, cif_path, charges, settings = task
    result = {
        "mv_id": material_id,
        "bvlain": version("bvlain"),
        **settings,
        "encut_eV": 5.0,
    }
    try:
        structure = Structure.from_file(cif_path)
        if isinstance(charges, list):
            structure.add_oxidation_state_by_site(charges)
        else:
            structure.add_oxidation_state_by_element(charges)
        if not structure.is_ordered or not np.isclose(structure.charge, 0):
            raise ValueError("Expected an ordered, charge-balanced structure.")
        result["oxidation_states"] = json.dumps(charges, sort_keys=True)
        calculator = Lain(verbose=False)
        calculator.read_structure(structure, oxi_check=False)
        calculator.bvse_distribution(
            mobile_ion=settings["mobile_ion"],
            r_cut=settings["r_cut"],
            resolution=settings["resolution"],
            k=settings["k"],
            f=settings["f"],
            use_softbv_covalent_radii=settings["use_softbv_covalent_radii"],
        )
        result.update(calculator.percolation_barriers(encut=5.0, n_jobs=1))
        result["status"] = "computed"
    except (KeyError, ValueError, RuntimeError, IndexError, TypeError) as error:
        result["status"] = "failed"
        result["error"] = str(error)
    return result


def save_checkpoint(rows, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", suffix=".tmp",
        dir=output.parent, delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
        pd.DataFrame(rows).to_csv(temporary, index=False)
    os.replace(temporary_path, output)


def load_previous(output, settings, retry_failed):
    if not output.exists():
        return [], set()
    previous = pd.read_csv(output)
    expected = {"bvlain": version("bvlain"), **settings, "encut_eV": 5.0}
    for column, value in expected.items():
        if column not in previous or not previous[column].eq(value).all():
            raise ValueError(
                f"Saved results use a different {column}. Select a new output file "
                "or restore the settings used for the previous run."
            )
    if retry_failed and "status" in previous:
        previous = previous[previous.status != "failed"]
    rows = previous.to_dict("records")
    return rows, set(previous.mv_id.astype(str))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=max(1, min(2, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--resolution", type=float, default=0.20)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--output", type=Path, default=ROOT / "bvse_results.csv")
    parser.add_argument("--retry-failed", action="store_true",
                        help="Recalculate IDs with failed rows in the existing output.")
    args = parser.parse_args()
    if args.workers < 1 or args.checkpoint_every < 1 or args.resolution <= 0:
        parser.error("Workers, checkpoint interval and resolution must be positive.")

    cif_files = sorted(CIF_DIR.glob("*.cif"))
    if not cif_files:
        parser.error(f"No CIF files were found in {CIF_DIR}")
    assignments = json.loads(CHARGES_FILE.read_text(encoding="utf-8"))
    settings = {
        "mobile_ion": "Li1+",
        "r_cut": 10.0,
        "resolution": args.resolution,
        "k": 100,
        "f": 0.74,
        "use_softbv_covalent_radii": False,
    }
    rows, completed = load_previous(args.output, settings, args.retry_failed)
    todo = []
    for path in cif_files:
        if path.stem in completed:
            continue
        charges = assignments.get(path.stem)
        if charges is None:
            todo.append({
                "mv_id": path.stem,
                "bvlain": version("bvlain"),
                **settings,
                "encut_eV": 5.0,
                "status": "failed",
                "error": "No standard charge-balanced oxidation-state guess is available.",
            })
            continue
        todo.append((path.stem, str(path), charges, settings))

    new_rows = 0
    pending = []
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for item in executor.map(calculate, (task for task in todo if isinstance(task, tuple))):
                pending.append(item)
                new_rows += 1
                print(
                    f"{new_rows} new rows. Latest {item['mv_id']} {item['status']} "
                    f"E_3D={item.get('E_3D', item.get('error', 'unavailable'))}",
                    flush=True,
                )
                if new_rows % args.checkpoint_every == 0:
                    save_checkpoint(rows + todo_missing(todo) + pending, args.output)
        missing = todo_missing(todo)
        save_checkpoint(rows + missing + pending, args.output)
    elif not args.output.exists():
        save_checkpoint(rows, args.output)

    total_rows = len(rows) + len(todo_missing(todo)) + new_rows
    print(f"Saved {total_rows} rows to {args.output}")


def todo_missing(todo):
    return [task for task in todo if isinstance(task, dict)]


if __name__ == "__main__":
    main()
