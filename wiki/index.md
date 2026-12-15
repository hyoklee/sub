# Wiki Index

## Overview

- [Overview](overview.md) — the dataset, what the data shows, clio-core and ALCF models in one page
- [Schema](CLAUDE.md) — how this wiki is kept
- [Log](log.md) — what was done, newest first

## Reports (../doc)

- [Key findings](../doc/sub_key_findings.md) — paper vs Zenodo data; Table 3 reproduced, 10 inconsistencies
- [2026-12-11 performance](../doc/20261211_sub_clio_cae_alcf_models.md) — ingest and analysis with/without clio-core; ALCF models × {clio-core, files}

## Sources

- [Paper](source-paper.md) — arXiv:2607.28306v2, the claims used as checks
- [Zenodo record](source-zenodo-record.md) — 15611778 v1.0.0: one 14.1 GB HDF5 + README, misc.zip, src.zip; layout and packaging
- [OMNI](source-omni.md) — `omni/marlinks_ns_das.omni.yaml`: 4 https transfers → `iowarp::sub/marlinks_ns`

## Concepts — data

- [Paper vs data](concept-paper-vs-data.md) — running list of verdicts and inconsistencies
- [Time and folds](concept-time-and-folds.md) — 228.3 h not 10 days, 20 h hole, 359 windows/hour, unequal folds
- [Noisy channels 59–61](concept-noisy-channels.md) — not zero in 862 windows, at the hourly file rollovers
- [Labels and ship_info](concept-labels-and-ship-info.md) — 24,250 vs 50,521 at 1 km (paper 22,347); type and size quality
- [Frequency bands](concept-frequency-bands.md) — Eq. 1 = fbands.csv; 4–96.95 Hz; notch 47.58–52.21 Hz
- [XGBoost baseline](concept-xgboost-baseline.md) — Table 3 reproduced; below-1 km MAE needs a proximity-restricted model
- [Hormuz transfer](concept-hormuz-transfer.md) — could this approach count ships in the Strait of Hormuz? Not as published; what a version there would need; which cables cross the strait
- [AIS check](concept-ais-check.md) — the vessel mix against VLIZ OpenAIS, June 2023; recreational craft missing from the labels (I-10)

## Concepts — clio-core and agents

- [CAE Zenodo HDF5 ingest](concept-cae-zenodo-hdf5-ingest.md) — prefetch, parallel inflate (95 s → 11 s)
- [clio-core performance](concept-clio-core-performance.md) — ingest, reads and analysis with and without clio-core
- [ALCF models](concept-alcf-models.md) — Tara, Minerva, Metis, Sophia endpoints; sweep scores
- [clio-agent harness](concept-clio-agent-harness.md) — unattended runs, locks, 16 checks

## Related wikis

- [well](https://github.com/hyoklee/well) — the Well; the harness and layout this repo follows
- [jerk](https://github.com/hyoklee/jerk) — MM-CleanJerk; the first of the series
