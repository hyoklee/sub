# Concept: the XGBoost baseline (Table 3) and day-wise CV

**Paper (§4.1, §4.4).**
- XGBoost gradient-boosted trees: η = 0.05, max depth 10, 500 rounds.
  The objective is binary cross-entropy for detection and MSE for
  distance.
- Day-wise 10-fold CV.
- Input: the feature vectors of NC contiguous channels averaged, with NC
  ∈ {10, 50, 250}.
- Detection uses a 1,000 m threshold. Class 0 is "closer than the
  threshold".
- Metrics: accuracy, global and class-wise F1, global MAE, and MAE below
  1,000 m.

**Reproduction** ([../src/ref/sub_verify.py](../src/ref/sub_verify.py)
`table3`, xgboost 3.4.1, `tree_method=hist`, 64 threads, 940 s for 90 fits):
- **Channel choice.** The paper does not say which NC channels. Here they
  are centred on index 125, channel 1565, the fairway crossing §2.5 names:
  - NC = 10 → channels 120–129;
  - NC = 50 → 100–149;
  - NC = 250 → all channels. The zeroed channels 59–61 scale every
    sample's mean by the same factor except in 862 windows, and trees are
    invariant to a common scale.
- **Folds:** one UTC day each, unequal in size
  ([concept-time-and-folds.md](concept-time-and-folds.md)). Metrics are the
  plain mean of the 10 per-fold values. "Global F1" is the support-weighted
  F1; the macro F1 is 84.7 / 86.8 / 87.6.

| NC | Acc | Global F1 | F1 class 0 (near) | F1 class 1 | Global MAE (m) | <1 km MAE, own model | <1 km MAE, global model |
|---|---|---|---|---|---|---|---|
| 10 | 87.23 (87.38) | 86.88 (87.01) | 78.55 (78.54) | 90.77 (91.06) | 930.6 (979.8) | 191.6 (196.9) | 675.6 |
| 50 | 88.86 (89.23) | 88.66 (88.99) | 81.86 (82.11) | 91.82 (92.29) | 844.8 (882.8) | 186.3 (191.3) | 523.7 |
| 250 | 89.33 (89.58) | 89.19 (89.43) | 83.12 (83.10) | 92.00 (92.47) | 799.7 (829.9) | 158.3 (171.0) | 421.4 |

The paper's values are in parentheses.

**Reading this.**
- **Classification** reproduces within 0.5 points, and class-0 F1 almost
  exactly. That holds even though the data's 1,000 m class counts are not
  the text's ([concept-labels-and-ship-info.md](concept-labels-and-ship-info.md)).
- **Global MAE** is 3.6–5.0% lower here, plausibly from seed and channel
  choice.
- **The below-1,000 m MAE** reproduces only with a regressor *trained and
  tested on windows under 1,000 m*. That is the paper's second "case", and
  it assumes the proximity is already known. The unrestricted regressor
  errs by 421–676 m on the same windows.
- **Hardest fold:** 22 June, the 2,464-window day after the 20 h hole, has
  the lowest accuracy at every NC (82.8–84.8%).
- **Baseline:** a constant "no vessel" classifier scores 67.6% accuracy.

Related: [concept-paper-vs-data.md](concept-paper-vs-data.md).
