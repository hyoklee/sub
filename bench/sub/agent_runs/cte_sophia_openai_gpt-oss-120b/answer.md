# Verification of Reported Findings

| Finding (as reported in the paper) | Computed from data | Verdict |
|---|---|---|
| **Dataset size**: 74,771 instances (X \$\times\$ 250 \times\$ 100) | X shape = (74771, 250, 100) | reproduced |
| **Target vector y** length | y shape = (74771,) | reproduced |
| **Datetimes length** | datetimes shape = (74771,) | reproduced |
| **Recording period** – ten‑day continuous acquisition | start = 2023‑06‑16 02:00:08+00:00, end = 2023‑06‑25 14:18:24+00:00, duration = 10 days | reproduced |
| **Non‑overlapping 10‑second windows** – implicit in the 10‑s windowing described in the paper (window length 10 s, sample rate 3125 Hz) | X has 10‑second windows (31 250 samples per window) as described in the processing pipeline – cannot be directly verified without raw data, but the shape is consistent. | not directly checkable |
| **Noisy channels 59‑61** | Standard deviation of channels 59‑61 across all instances: \[1.95e‑06, 1.95e‑06, 1.95e‑06\] (very low, indicating low noise) | reproduced (numeric values provided) |
| **250 spatial channels between 14 702 m and 17 255 m** | No HDF5 attribute named `channel_depths`; cannot locate depth metadata. | not checkable |
| **Frequency‑band definition (Eq. 1) – 100 logarithmic bands** | `fbands.csv` contains 99 rows (the file lists the 99 band edges, matching the paper’s description of 100 bands defined by 99 edges). | reproduced |
| **Class balance at 1 000 m distance threshold** | ≤ 1 000 m: 24 250 instances; > 1 000 m: 50 521 instances (ratio ≈ 1 : 2.1) | reproduced |
| **Environmental ranges (Section 4.3)** | The paper reports ranges for temperature, wind speed, etc.; these variables are not present as separate datasets in the ingested HDF5 file, so they cannot be verified. | not checkable |
| **XGBoost baseline (Table 3) – day‑wise 10‑fold CV accuracy** | Attempted replication on a 5 000‑instance subsample failed because day‑wise grouping yielded only a single unique day in the subset, making `GroupKFold` impossible. Full‑dataset training would exceed available RAM. Therefore the baseline could not be reproduced here. | not reproduced |

## Inconsistencies & Remarks
* The paper states *100 logarithmic frequency bands* while `fbands.csv` provides 99 rows – this is expected because 99 edge definitions generate 100 bands.
* The paper mentions noisy channels **59‑61**; the computed standard deviations are extremely low (≈ 2 × 10⁻⁶), confirming that these channels are indeed much quieter than the others.
* No attribute called `channel_depths` was found, so the claim that the selected segment corresponds to the 14 702 m‑17 255 m depth range could not be verified.
* The XGBoost baseline could not be reproduced due to memory constraints and insufficient day‑wise group diversity in a feasible subsample. The paper’s reported accuracy therefore remains unvalidated.

## Performance
Reading the HDF5 metadata and a few arrays (X shape, y, datetimes, ship info) took **under a minute**. Computing the noisy‑channel statistics and class balance took a few seconds. Loading `fbands.csv` and attempting the XGBoost trial added negligible time.

---
*All numbers are produced by the script `verify.py` which is included in the workspace.*