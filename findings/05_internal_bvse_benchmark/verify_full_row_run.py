"""Check that the full-context result and the all-row prediction table match the data."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

OUT = Path(__file__).resolve().parent / "results"


def main():
    manifest = pd.read_csv(OUT / "material_manifest.csv").set_index("mv_id", verify_integrity=True)
    context = pd.read_csv(OUT / "tabpfn_context_ids.csv").set_index("mv_id", verify_integrity=True)
    metadata = json.loads((OUT / "tabpfn_metadata.json").read_text(encoding="utf8"))
    training = manifest.query("split == 'train'")
    assert set(context.index) == set(training.index)
    assert metadata["context_rows"] == len(training) == 4327
    assert metadata["row_subsampling"] is False

    scored = {}
    for split in ("validation", "test"):
        expected = manifest.query("split == @split")
        actual = pd.read_csv(OUT / f"tabpfn_{split}_predictions.csv").set_index("mv_id", verify_integrity=True)
        assert set(actual.index) == set(expected.index)
        np.testing.assert_array_equal(actual.label, expected.loc[actual.index, "BVSE_3D"])
        assert actual.probability.between(0,1).all()
        scored[split] = len(actual)
    metrics = pd.read_csv(OUT / "tabpfn_test_summary.csv").iloc[0]
    np.testing.assert_allclose(metrics.F1, f1_score(actual.label, actual.probability >= metrics.threshold))
    np.testing.assert_allclose(metrics.average_precision, average_precision_score(actual.label, actual.probability))

    predictions = pd.read_csv(OUT / "all_8006_conventional_predictions.csv").set_index("mv_id", verify_integrity=True)
    assert set(predictions.index) == set(manifest.index)
    failed = predictions.loc[manifest.query("split == 'excluded'").index]
    assert len(failed) == 795 and failed.BVSE_3D.isna().all()
    probs = predictions.filter(like="_probability")
    assert probs.shape == (8006,8) and probs.notna().all().all()
    report = {
        "tabpfn_training_rows_confirmed": len(context),
        "tabpfn_scored_rows": scored,
        "tabpfn_test_metrics_recomputed": ["F1", "average_precision"],
        "conventional_prediction_rows": len(predictions),
        "conventional_models": probs.shape[1],
        "failed_calculations_without_reference_label": len(failed),
    }
    (OUT / "full_row_verification.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
