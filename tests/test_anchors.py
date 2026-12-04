from pathlib import Path

from evalforge.anchors import anchor_coverage, select_adaptive_anchors
from evalforge.data import build_synthetic_fixture, load_pairs, split_calibration_groups


def test_adaptive_anchors_are_source_group_unique_and_have_continuous_coverage(
    tmp_path: Path,
) -> None:
    path = tmp_path / "pairs.csv"
    build_synthetic_fixture(path, groups_per_domain=32)
    frame = load_pairs(path)
    calibration = frame.loc[frame["split"] == "calibration"]
    anchor_fit, _ = split_calibration_groups(calibration)
    selected = select_adaptive_anchors(anchor_fit, budget=min(12, len(anchor_fit)))
    assert len(selected.item_ids) > 0
    assert selected.diagnostics["source_group"].nunique() == len(selected.diagnostics)
    coverage = anchor_coverage(frame.loc[frame["split"] == "final"], selected.diagnostics)
    assert ((coverage >= 0.0) & (coverage <= 1.0)).all()
    assert len(set(coverage.round(6))) > 1


def test_coverage_chunks_preserve_dense_scores(monkeypatch):
    import numpy as np
    import pandas as pd

    import evalforge.anchors as module

    monkeypatch.setattr(module, "anchor_state_features", lambda frame: frame.to_numpy())
    rng = np.random.default_rng(42)
    a = pd.DataFrame(rng.random((250, 8)))
    frame = pd.concat([a, a, a], ignore_index=True)
    frame.iloc[1::2, 0] += 0.01
    scale = np.maximum(np.std(a.to_numpy(), axis=0), 0.25)
    dense = np.sqrt(((frame.to_numpy()[:, None] - a.to_numpy()[None, :]) / scale) ** 2).mean(axis=2)
    np.testing.assert_array_equal(module.anchor_coverage(frame, a), np.exp(-dense.min(axis=1)))
