| model | cluster | data | rc | wall (s) | output tokens | input tokens | deliverables | verify.py re-run | score | discovery | outside refs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| beam-1.0-fp8 | tara | posix | 124 | 5,410 | — | — | none | — | 0/16 | 0/8 | 0 |
| ergo | minerva | cte | 124 | 5,436 | — | — | none | — | 0/16 | 0/8 | 1 |
| ergo | tara | cte | 124 | 5,424 | — | — | verify | fails (1) | 0/16 | 0/8 | 0 |
| ergo | minerva | posix | 124 | 5,408 | — | — | none | — | 0/16 | 0/8 | 1 |
| ergo | tara | posix | 1 | 2,319 | 0 | 0 | none | — | 0/16 | 0/8 | 0 |
| google_gemma-4-31B-it-262k | tara | cte | 0 | 1,727 | 12,765 | 981,245 | verify+answer | 818.23 s | 7/16 | 1/8 | 0 |
| google_gemma-4-31B-it-262k | tara | posix | 124 | 5,413 | — | — | none | — | 0/16 | 0/8 | 0 |
| gpt-oss-120b | metis | posix | 124 | 5,415 | — | — | none | — | 0/16 | 0/8 | 0 |
| inkling-2-small | tara | cte | 124 | 5,417 | — | — | verify | fails (timeout) | 0/16 | 0/8 | 0 |
| inkling-2-small | minerva | posix | 124 | 5,423 | — | — | verify+answer | fails (timeout) | 15/16 | 7/8 | 0 |
| inkling-2-small | tara | posix | 124 | 5,424 | — | — | verify | fails (timeout) | 0/16 | 0/8 | 0 |
| inkling-bf16 | tara | posix | 0 | 2,950 | 18,282 | 2,936,704 | verify+answer | 29.91 s | 11/16 | 3/8 | 0 |
| mistral-large-4 | tara | cte | 0 | 4,179 | 106,044 | 10,116,239 | verify+answer | fails (timeout) | 15/16 | 7/8 | 1 |
| mistral-large-4 | tara | posix | 124 | 5,417 | — | — | verify | fails (timeout) | 0/16 | 0/8 | 0 |
| mistral-large-4-nvfp4 | minerva | cte | 124 | 5,425 | — | — | verify | fails (1) | 0/16 | 0/8 | 0 |
| mistral-large-4-nvfp4 | minerva | posix | 143 | 4,624 | — | — | verify | fails (timeout) | 0/16 | 0/8 | 0 |
| muse-spark-bf16 | tara | cte | 124 | 5,416 | — | — | verify | fails (timeout) | 0/16 | 0/8 | 0 |
| muse-spark-bf16 | minerva | posix | 0 | 4,623 | 45,508 | 3,686,463 | verify+answer | fails (timeout) | 16/16 | 8/8 | 2 |
| muse-spark-bf16 | tara | posix | 0 | 2,864 | 60,516 | 3,794,232 | verify+answer | fails (timeout) | 15/16 | 7/8 | 1 |
| openai_gpt-oss-120b | tara | posix | 124 | 5,429 | — | — | none | — | 0/16 | 0/8 | 1 |

| model | score cte | score posix | discovery cte | discovery posix | wall cte (s) | wall posix (s) | output tokens cte | output tokens posix |
|---|---|---|---|---|---|---|---|---|
| beam-1.0-fp8 (tara) | — | 0/16 | — | 0/8 | — | 5,410 | — | — |
| ergo (minerva) | 0/16 | 0/16 | 0/8 | 0/8 | 5,436 | 5,408 | — | — |
| ergo (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 5,424 | 2,319 | — | 0 |
| google_gemma-4-31B-it-262k (tara) | 7/16 | 0/16 | 1/8 | 0/8 | 1,727 | 5,413 | 12,765 | — |
| gpt-oss-120b (metis) | — | 0/16 | — | 0/8 | — | 5,415 | — | — |
| inkling-2-small (minerva) | — | 15/16 | — | 7/8 | — | 5,423 | — | — |
| inkling-2-small (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 5,417 | 5,424 | — | — |
| inkling-bf16 (tara) | — | 11/16 | — | 3/8 | — | 2,950 | — | 18,282 |
| mistral-large-4 (tara) | 15/16 | 0/16 | 7/8 | 0/8 | 4,179 | 5,417 | 106,044 | — |
| mistral-large-4-nvfp4 (minerva) | 0/16 | 0/16 | 0/8 | 0/8 | 5,425 | 4,624 | — | — |
| muse-spark-bf16 (minerva) | — | 16/16 | — | 8/8 | — | 4,623 | — | 45,508 |
| muse-spark-bf16 (tara) | 0/16 | 15/16 | 0/8 | 7/8 | 5,416 | 2,864 | — | 60,516 |
| openai_gpt-oss-120b (tara) | — | 0/16 | — | 0/8 | — | 5,429 | — | — |
