"""Compute percolation barriers for the supplied ordered lithium bromide CIFs."""

from argparse import ArgumentParser
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from bvlain import Lain
from pymatgen.core import Structure

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT if (ROOT / "datasets").is_dir() else ROOT / "git/novelelectrolyte"
DEFAULT_CIFS = REPO / "datasets/top_15_cif"
FORMAL_CHARGES = dict.fromkeys(("Li", "Rb", "Cs"), 1) | dict.fromkeys(
    ("Ca", "Sr", "Ba"), 2
) | dict.fromkeys(("Pr", "Nd", "Sm", "Tb", "Dy", "Ho"), 3) | {"Br": -1}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cif-dir", type=Path, default=DEFAULT_CIFS)
    parser.add_argument("--output", type=Path, default=ROOT / "findings/02_results/bvlain_shortlist.csv")
    parser.add_argument("--resolution", type=float, default=0.20)
    parser.add_argument("--oxidation-states", type=Path,
                        help="JSON keyed by material ID, with per-element maps or per-site lists")
    parser.add_argument("--checkpoint-every", type=int, default=25,
                        help="Write progress after this many new structures")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from an existing output after checking its settings")
    args = parser.parse_args()
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    files = sorted(args.cif_dir.glob("*.cif"))
    if not files:
        parser.error("No CIF files found.")

    assignments = json.loads(args.oxidation_states.read_text(encoding="utf-8")) if args.oxidation_states else None
    params = dict(mobile_ion="Li1+", r_cut=10.0, resolution=args.resolution, k=100, f=0.74,
                  use_softbv_covalent_radii=False)
    records = []
    processed_ids = set()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and args.output.exists():
        previous = pd.read_csv(args.output)
        settings = ["bvlain", "mobile_ion", "r_cut", "resolution", "k", "f",
                    "use_softbv_covalent_radii", "encut_eV"]
        for column in settings:
            expected = version("bvlain") if column == "bvlain" else (
                5.0 if column == "encut_eV" else params.get(column)
            )
            if column not in previous or not previous[column].eq(expected).all():
                parser.error(f"Cannot resume because saved {column} differs from this run")
        records = previous.to_dict("records")
        processed_ids = set(previous.mv_id.astype(str))
    for file in files:
        if file.stem in processed_ids:
            continue
        row = {"mv_id": file.stem, "bvlain": version("bvlain"), **params, "encut_eV": 5.0}
        try:
            struct = Structure.from_file(file)
            charges = assignments[file.stem] if assignments is not None else {
                element.symbol: FORMAL_CHARGES[element.symbol] for element in struct.composition.elements
            }
            if isinstance(charges, list):
                struct.add_oxidation_state_by_site(charges)
            else:
                struct.add_oxidation_state_by_element(charges)
            if not struct.is_ordered or not np.isclose(struct.charge, 0):
                raise ValueError("Expected a charge-balanced ordered structure.")
            row["oxidation_states"] = json.dumps(charges, sort_keys=True)
            calc = Lain(verbose=False)
            calc.read_structure(struct, oxi_check=False)
            calc.bvse_distribution(**params)
            row.update(calc.percolation_barriers(encut=5.0, n_jobs=1))
            row["status"] = "computed"
        except (KeyError, ValueError, RuntimeError, IndexError, TypeError) as exc:
            row["status"] = "failed"
            row["error"] = str(exc)
        records.append(row)
        print(file.stem, row["status"], row.get("E_3D", row.get("error")), flush=True)
        if (len(records) - len(processed_ids)) % args.checkpoint_every == 0:
            pd.DataFrame(records).to_csv(args.output, index=False)
    pd.DataFrame(records).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
