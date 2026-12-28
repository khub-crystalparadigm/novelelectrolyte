"""Load the feature matrix and share a single material-level split across runs."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "tabpfn" / "training_dataset.csv"
DEFAULT_RUN_DIR = ROOT / "runs" / "review"
RANDOM_STATE = 42
SPLITS = ("Train", "Val", "Test")


def run_parser(description):
    parser = ArgumentParser(description=description)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    return parser


def load_and_split_data(dataset_path=DATASET_PATH, run_dir=DEFAULT_RUN_DIR):
    """Use a saved 70/15/15 stratified split tied to the input file checksum."""
    contents = Path(dataset_path).read_bytes()
    checksum = sha256(contents).hexdigest()
    data = pd.read_csv(BytesIO(contents), dtype={"mv_id": str}).set_index("mv_id")
    if data.index.hasnans or not data.index.is_unique:
        raise ValueError("Expected one unique mv_id per feature row.")
    if set(data["label"]) != {0, 1}:
        raise ValueError("Expected binary BVSE labels encoded as 0 and 1.")

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "split_manifest.csv"
    if not manifest_path.exists():
        train, remainder = train_test_split(
            data.index, test_size=0.30, random_state=RANDOM_STATE, stratify=data["label"]
        )
        val, test = train_test_split(
            remainder, test_size=0.50, random_state=RANDOM_STATE,
            stratify=data.loc[remainder, "label"],
        )
        manifest = pd.concat([
            pd.DataFrame({"mv_id": ids, "Split": split, "Dataset SHA256": checksum})
            for split, ids in zip(SPLITS, (train, val, test))
        ])
        with manifest_path.open("x", encoding="utf-8", newline="") as stream:
            manifest.to_csv(stream, index=False)

    manifest = pd.read_csv(manifest_path, dtype={"mv_id": str})
    if (
        set(manifest["Dataset SHA256"]) != {checksum}
        or manifest["mv_id"].duplicated().any()
        or set(manifest["mv_id"]) != set(data.index)
        or set(manifest["Split"]) != set(SPLITS)
    ):
        raise ValueError(f"Split manifest does not match the dataset. Use a new run directory: {run_dir}")

    feature_cols = data.columns.drop(["Formula", "label"]).to_list()
    groups = [data.loc[manifest.loc[manifest["Split"] == split, "mv_id"]] for split in SPLITS]
    if any(set(group["label"]) != {0, 1} for group in groups):
        raise ValueError("Every split must contain both BVSE classes.")
    return (
        *(group[feature_cols] for group in groups),
        *(group["label"] for group in groups),
        feature_cols,
    )
