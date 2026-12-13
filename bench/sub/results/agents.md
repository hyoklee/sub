| model | cluster | data | rc | wall (s) | output tokens | input tokens | deliverables | verify.py re-run | score | discovery | outside refs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| beam-1.0-fp8 | tara | cte | 0 | 255 | 11,868 | 1,380,703 | none | — | 0/16 | 0/8 | 0 |
| beam-1.0-fp8 | tara | posix | 124 | 2,710 | — | — | none | — | 0/16 | 0/8 | 0 |
| google_gemma-4-31B-it-262k | tara | cte | 99 | — | — | — | none | — | 0/16 | 0/8 | 0 |
| google_gemma-4-31B-it-262k | tara | posix | 124 | 2,712 | — | — | none | — | 0/16 | 0/8 | 0 |
| mistral-large-4 | tara | cte | 124 | 2,714 | — | — | none | — | 0/16 | 0/8 | 1 |
| mistral-large-4 | tara | posix | 124 | 2,710 | — | — | none | — | 0/16 | 0/8 | 1 |
| muse-spark-bf16 | tara | cte | 124 | 2,712 | — | — | none | — | 0/16 | 0/8 | 0 |
| muse-spark-bf16 | tara | posix | 124 | 2,723 | — | — | none | — | 0/16 | 0/8 | 1 |
| nemotron-3-ultra | tara | cte | 0 | 2,147 | 39,039 | 3,148,345 | verify+answer | 298.29 s | 15/16 | 7/8 | 0 |
| nemotron-3-ultra | tara | posix | 0 | 2,703 | 39,189 | 3,892,873 | verify+answer | 134.16 s | 14/16 | 6/8 | 0 |
| nemotron-35-super-vl | tara | cte | 0 | 2,677 | 73,625 | 4,071,985 | verify+answer | fails (timeout) | 15/16 | 7/8 | 0 |
| nemotron-35-super-vl | tara | posix | 0 | 1,925 | 72,748 | 3,263,875 | verify+answer | 418.41 s | 14/16 | 6/8 | 0 |
| openai_gpt-oss-120b | tara | cte | 0 | 145 | 9,237 | 626,972 | verify+answer | 11.29 s | 4/16 | 0/8 | 0 |
| openai_gpt-oss-120b | tara | posix | 124 | 2,712 | — | — | verify | 418.47 s | 0/16 | 0/8 | 0 |
| openai_gpt-oss-20b | tara | cte | 0 | 174 | 19,386 | 1,108,371 | none | — | 0/16 | 0/8 | 0 |
| openai_gpt-oss-20b | tara | posix | 0 | 186 | 13,128 | 917,216 | none | — | 0/16 | 0/8 | 0 |

| model | score cte | score posix | discovery cte | discovery posix | wall cte (s) | wall posix (s) | output tokens cte | output tokens posix |
|---|---|---|---|---|---|---|---|---|
| beam-1.0-fp8 (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 255 | 2,710 | 11,868 | — |
| google_gemma-4-31B-it-262k (tara) | 0/16 | 0/16 | 0/8 | 0/8 | — | 2,712 | — | — |
| mistral-large-4 (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 2,714 | 2,710 | — | — |
| muse-spark-bf16 (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 2,712 | 2,723 | — | — |
| nemotron-3-ultra (tara) | 15/16 | 14/16 | 7/8 | 6/8 | 2,147 | 2,703 | 39,039 | 39,189 |
| nemotron-35-super-vl (tara) | 15/16 | 14/16 | 7/8 | 6/8 | 2,677 | 1,925 | 73,625 | 72,748 |
| openai_gpt-oss-120b (tara) | 4/16 | 0/16 | 0/8 | 0/8 | 145 | 2,712 | 9,237 | — |
| openai_gpt-oss-20b (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 174 | 186 | 19,386 | 13,128 |
