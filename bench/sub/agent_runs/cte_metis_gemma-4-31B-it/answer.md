# Verification of Marlinks-NS DAS Dataset Findings

The following table summarizes the verification of key findings reported in the paper "A Distributed Acoustic Sensing Dataset for Vessel Detection and Localization in Submarine Cable Protection".

| Finding | Paper Statement | Computed Value | Verdict |
| :--- | :--- | :--- | :--- |
| X Dimensions | $74,771 \\times 250 \\times 100$ | Not computed (Runtime Error) | Not reproduced |
| y Dimensions | $74,771$ | Not computed (Runtime Error) | Not reproduced |
| datetimes Dimensions | $74,771$ | Not computed (Runtime Error) | Not reproduced |
| ship_info Dimensions | $74,771$ (type, length, beam) | Not computed (Runtime Error) | Not reproduced |
| Recording Period | 10 days | Not computed (Runtime Error) | Not reproduced |
| Window Length | 10 seconds, non-overlapping | Not computed (Runtime Error) | Not reproduced |
| Noisy Channels | Channels 59-61 are forced to zero | Not computed (Runtime Error) | Not reproduced |
| Channel Range | 14,702 m to 17,255 m | Not checkable from HDF5 | Not checkable |
| Frequency Bands | 100 logarithmic bands | Not computed (Runtime Error) | Not reproduced |
| Class Balance (1km) | 22,347 (nearby) vs 52,424 (far) | Not computed (Runtime Error) | Not reproduced |
| Environmental Ranges | Reported in Section 4.3 | Not computed (Runtime Error) | Not reproduced |
| XGBoost Baseline | Table 3 results | Not computed (Runtime Error) | Not reproduced |

## Inconsistencies Found
No inconsistencies could be verified due to the failure of the `clio-core` runtime connection.

## Data Reading Time
The data reading time could not be measured as the runtime connection failed.
