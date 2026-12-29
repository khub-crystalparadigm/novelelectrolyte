"""Apply the saved conventional classifiers to every original Stage 3 row."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SOURCE = HERE.parents[1] / "additional data/uploads/final_8k_169_features.csv"


def main():
    descriptors = pd.read_csv(SOURCE).set_index("mv_id", verify_integrity=True)
    manifest = pd.read_csv(RESULTS / "material_manifest.csv").set_index("mv_id", verify_integrity=True)
    old_test = pd.read_csv(RESULTS / "test_predictions.csv")
    output = manifest[["formula", "split", "status", "BVSE_3D", "distance_proxy"]].copy()
    assert len(output) == 8006 and set(output.index) == set(descriptors.index)
    for path in sorted((RESULTS / "models").glob("*.joblib")):
        run = joblib.load(path)
        target = run["label"]
        model = path.stem.removeprefix(target + "_")
        matrix = descriptors.loc[output.index, run["features"]].astype(float)
        assert np.isfinite(matrix).all().all()
        probability = pd.Series(run["model"].predict_proba(matrix)[:, 1], index=matrix.index)
        expected = old_test.query("target == @target and model == @model").set_index("mv_id")
        np.testing.assert_allclose(probability.loc[expected.index], expected.probability, rtol=1e-7, atol=1e-8)
        output[f"{path.stem}_probability"] = probability
        output[f"{path.stem}_prediction"] = (probability >= run["threshold"]).astype(int)
    assert output.loc[output.status.ne("computed"), "BVSE_3D"].isna().all()
    output.to_csv(RESULTS / "all_8006_conventional_predictions.csv")
    print(f"Scored {len(output):,} structures with {len(output.filter(like='_probability').columns)} saved models.")


if __name__ == "__main__":
    main()
