# When a pairwise preference can enter training

Technical report · anchor-eval

AnchorEval studies the label that a preference model would learn from. Two responses may receive a confident ranking even when the judge reverses its choice after a position swap. The system uses verifier evidence, disagreement and reference coverage to decide which pairs require another judgment.

## A comparison with explicit data roles

C0 covers cases with deterministic evidence. C1 uses the raw judge and C2 fits a text-pair classifier with swap augmentation. C3 calibrates against stratified static anchors. C4 selects references adaptively and estimates the chance that the evaluator is correct. C5 adds a routing policy.

The correctness model sees margin, verifier availability, order disagreement, style sensitivity, rubric uncertainty, length asymmetry and anchor coverage. Anchor fitting and confidence fitting use disjoint source groups within calibration. The training split fits the text model and blend. Only the policy split can set thresholds. Preference-pool construction and final evaluation each have separate data.

## What an improvement would require

Let $A$ contain automatically accepted pairs out of $N$ eligible pairs. Coverage is $|A|/N$. Selective error is the count of incorrect labels in $A$ divided by $|A|$ and is undefined for an empty pool. Compare errors at matched coverage and record escalation and quarantine separately. Otherwise a policy can improve apparent precision simply by withholding more pairs. A verifier conflict can require quarantine even at a large score margin.

## Recorded checks

| Check | Evidence | Interpretation |
| --- | --- | --- |
| Controlled validation | 5 seeds, 30 candidate-seed rows | Six candidate paths exercised per seed |
| FinQA archive adapter | 491 pairs from 500 requested examples | Pair construction coverage of 98.2% |
| v1.5 test suite | 48 tests passed | Software and loader contracts |

The 98.2% figure measures ingestion. It says nothing about judge accuracy. Run `python -m evalforge run --config configs/smoke.yaml` for the CPU path. The v1.5 record distinguishes mocked loader tests from native BF16 scoring. A frozen external comparison and equal-budget downstream training would be necessary to attribute a preference-learning gain to routing.

## Source record

- [Project documentation at 4b63d26d9](https://github.com/ReviveCoding/anchor-eval/blob/4b63d26d9d7d6403a5c6b5b210052ccaa5d04dbb/README.md)
- [VALIDATION_V1_5.md](https://github.com/ReviveCoding/anchor-eval/blob/4b63d26d9d7d6403a5c6b5b210052ccaa5d04dbb/VALIDATION_V1_5.md)
- [docs/CLAIM_BOUNDARY.md](https://github.com/ReviveCoding/anchor-eval/blob/4b63d26d9d7d6403a5c6b5b210052ccaa5d04dbb/docs/CLAIM_BOUNDARY.md)
- [src/evalforge/anchors.py](https://github.com/ReviveCoding/anchor-eval/blob/4b63d26d9d7d6403a5c6b5b210052ccaa5d04dbb/src/evalforge/anchors.py)
- [docs/GPU_DPO_PROTOCOL.md](https://github.com/ReviveCoding/anchor-eval/blob/4b63d26d9d7d6403a5c6b5b210052ccaa5d04dbb/docs/GPU_DPO_PROTOCOL.md)
