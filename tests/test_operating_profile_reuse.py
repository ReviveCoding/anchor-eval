import numpy as np
import pandas as pd
import pytest

from evalforge.candidates import CandidatePrediction
from evalforge.evaluation import operating_profile_scenarios


@pytest.mark.parametrize("capacities", [(), (0.0, 0.25, 0.5, 1.0), (1.0, 0.25, 0.25)])
def test_operating_profiles_preserve_capacity_order_and_guardrails(capacities):
    frame = pd.DataFrame(
        {
            "gold_preference": ["A"] * 4,
            "deterministic_verifiable": [False, True, False, False],
            "verifier_preference": ["A", "B", "A", "A"],
            "raw_judge_p_a": [0.8, 0.8, 0.8, 0.8],
            "raw_judge_p_a_swapped": [0.2, 0.2, 0.2, 0.2],
            "raw_judge_p_a_style": [0.8, 0.8, 0.2, 0.8],
            "raw_judge_p_a_style_swapped": [0.2, 0.2, 0.8, 0.2],
        }
    )
    prediction = CandidatePrediction(
        candidate_id="fixture",
        p_a=np.array([0.8, 0.8, 0.8, 0.2]),
        p_correct=np.array([0.9, 0.95, 0.99, 0.7]),
        route=np.array(["UNROUTED"] * 4),
        reason_code=np.array([""] * 4),
        latency_ms=0.0,
        metadata={},
    )
    profiles = operating_profile_scenarios(frame, prediction, 0.0, 0.2, 0.2, capacities)
    if not capacities:
        assert profiles.empty
        return
    assert profiles["profile"].tolist() == [
        f"review_capacity_{int(round(c * 100))}pct" for c in capacities
    ]
    for capacity, row in zip(capacities, profiles.to_dict("records"), strict=True):
        assert row["feasible"] == (capacity >= 0.75)
        if capacity >= 0.75:
            assert row["coverage"] == 0.25
            assert row["threshold"] == 0.9
            assert row["wrong_auto_label_rate"] == 0.0


def test_frozen_recommendation_survives_final_error():
    from evalforge.evaluation import evaluate_frozen_profiles

    final = pd.DataFrame(
        dict(
            gold_preference=["B"],
            deterministic_verifiable=[False],
            verifier_preference=["B"],
            raw_judge_p_a=[0.8],
            raw_judge_p_a_swapped=[0.2],
            raw_judge_p_a_style=[0.8],
            raw_judge_p_a_style_swapped=[0.2],
        )
    )
    prediction = CandidatePrediction(
        candidate_id="fixture",
        p_a=np.array([0.8]),
        p_correct=np.array([0.9]),
        route=np.array(["UNROUTED"]),
        reason_code=np.array([""]),
        latency_ms=0,
        metadata={},
    )
    policy = final.assign(gold_preference="A")
    frozen = operating_profile_scenarios(policy, prediction, 0.0, 0.2, 0.2)
    result = evaluate_frozen_profiles(frozen, final, prediction, 0.2, 0.2)
    assert result.threshold.equals(frozen.threshold)
    assert result.policy_wrong_auto_label_rate.eq(0).all()
    assert result.final_wrong_auto_label_rate.eq(1).all()


def test_invalid_release_metrics_or_thresholds_block():
    from evalforge.evaluation import select_release_decision

    metrics = dict(
        wrong_auto_label_rate=0.01,
        auto_accept_raw_order_flip_rate=0.01,
        auto_accept_raw_style_flip_rate=0.01,
        ece_correctness=0.01,
        auto_accept_coverage=0.9,
    )
    thresholds = dict(
        max_wrong_auto_label_rate=0.1,
        max_order_flip_rate=0.1,
        max_style_flip_rate=0.1,
        max_ece=0.1,
        min_auto_accept_coverage=0.8,
    )

    def status(values, limits):
        return select_release_decision(
            values,
            **limits,
            source_type="external_benchmark",
            provenance_verified=True,
            raw_judge_statuses={"local_scored"},
            policy_feasible=True,
        ).status

    assert status(metrics, thresholds) == "PASS"
    for bad in (float("nan"), float("inf"), -1, 1.01, None, False):
        for key in metrics:
            assert status({**metrics, key: bad}, thresholds) == "BLOCK"
        for key in thresholds:
            assert status(metrics, {**thresholds, key: bad}) == "BLOCK"
