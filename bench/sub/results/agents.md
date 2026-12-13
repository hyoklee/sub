| model | cluster | data | rc | wall (s) | output tokens | input tokens | deliverables | verify.py re-run | score | discovery | outside refs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Mistral-Large-3-675B-Instruct-2512 | metis | cte | 0 | 35 | 448 | 852 | none | — | 0/16 | 0/8 | 0 |
| Mistral-Large-3-675B-Instruct-2512 | metis | posix | 0 | 36 | 448 | 685 | none | — | 0/16 | 0/8 | 0 |
| arcee-ai_Trinity-Large-Thinking-W4A16 | sophia | cte | 1 | 75 | 0 | 657 | none | — | 0/16 | 0/8 | 0 |
| arcee-ai_Trinity-Large-Thinking-W4A16 | sophia | posix | 1 | 48 | 0 | 0 | none | — | 0/16 | 0/8 | 0 |
| beam-1.0-fp8 | tara | cte | 0 | 255 | 11,868 | 1,380,703 | none | — | 0/16 | 0/8 | 0 |
| beam-1.0-fp8 | tara | posix | 124 | 2,710 | — | — | none | — | 0/16 | 0/8 | 0 |
| ergo | minerva | cte | 1 | 1,900 | 0 | 0 | none | — | 0/16 | 0/8 | 0 |
| ergo | tara | cte | 124 | 2,720 | — | — | none | — | 0/16 | 0/8 | 0 |
| ergo | minerva | posix | 1 | 2,126 | 0 | 0 | none | — | 0/16 | 0/8 | 0 |
| ergo | tara | posix | 124 | 2,713 | — | — | none | — | 0/16 | 0/8 | 1 |
| gemma-4-31B-it | metis | cte | 0 | 931 | 19,989 | 2,062,193 | verify+answer | 44.96 s | 5/16 | 0/8 | 0 |
| gemma-4-31B-it | metis | posix | 0 | 2,439 | 19,776 | 1,211,683 | verify+answer | 471.38 s | 11/16 | 3/8 | 0 |
| google_gemma-4-26B-A4B-it | sophia | cte | 1 | 77 | 0 | 657 | none | — | 0/16 | 0/8 | 0 |
| google_gemma-4-26B-A4B-it | sophia | posix | 1 | 47 | 0 | 0 | none | — | 0/16 | 0/8 | 0 |
| google_gemma-4-31B-it | sophia | cte | 1 | 1,430 | 35,323 | 2,670,660 | none | — | 0/16 | 0/8 | 0 |
| google_gemma-4-31B-it | sophia | posix | 0 | 1,313 | 10,462 | 791,979 | verify+answer | fails (timeout) | 8/16 | 1/8 | 0 |
| google_gemma-4-31B-it-262k | tara | cte | 124 | 2,719 | — | — | verify | fails (timeout) | 0/16 | 0/8 | 0 |
| google_gemma-4-31B-it-262k | tara | posix | 124 | 2,712 | — | — | none | — | 0/16 | 0/8 | 0 |
| google_gemma-4-E4B-it | sophia | cte | 0 | 50 | 596 | 92,871 | none | — | 0/16 | 0/8 | 0 |
| google_gemma-4-E4B-it | sophia | posix | 0 | 137 | 9,765 | 98,552 | none | — | 0/16 | 0/8 | 0 |
| gpt-oss-120b | metis | cte | 0 | 1,025 | 17,997 | 555,091 | verify+answer | 170.53 s | 8/16 | 2/8 | 0 |
| gpt-oss-120b | metis | posix | 124 | 2,713 | — | — | none | — | 0/16 | 0/8 | 0 |
| inkling-2-small | minerva | cte | 1 | 98 | 379 | 60,900 | none | — | 0/16 | 0/8 | 0 |
| inkling-2-small | tara | cte | 124 | 2,731 | — | — | verify | fails (timeout) | 0/16 | 0/8 | 0 |
| inkling-2-small | minerva | posix | 124 | 2,717 | — | — | verify | fails (timeout) | 0/16 | 0/8 | 0 |
| inkling-2-small | tara | posix | 124 | 2,723 | — | — | verify | 481.42 s | 0/16 | 0/8 | 0 |
| inkling-bf16 | tara | cte | 0 | 2,524 | 16,874 | 1,834,927 | verify+answer | 18.7 s | 14/16 | 6/8 | 0 |
| inkling-bf16 | tara | posix | 124 | 2,714 | — | — | verify | fails (1) | 0/16 | 0/8 | 1 |
| mistral-large-4 | tara | cte | 124 | 2,714 | — | — | none | — | 0/16 | 0/8 | 1 |
| mistral-large-4 | tara | posix | 124 | 2,710 | — | — | none | — | 0/16 | 0/8 | 1 |
| mistral-large-4-nvfp4 | minerva | cte | 124 | 2,717 | — | — | verify | fails (1) | 0/16 | 0/8 | 0 |
| mistral-large-4-nvfp4 | minerva | posix | 124 | 2,715 | — | — | verify | fails (timeout) | 0/16 | 0/8 | 2 |
| muse-spark-bf16 | minerva | cte | 124 | 2,714 | — | — | verify+answer | fails (timeout) | 16/16 | 8/8 | 8 |
| muse-spark-bf16 | tara | cte | 124 | 2,712 | — | — | none | — | 0/16 | 0/8 | 0 |
| muse-spark-bf16 | minerva | posix | 124 | 2,712 | — | — | none | — | 0/16 | 0/8 | 0 |
| muse-spark-bf16 | tara | posix | 124 | 2,723 | — | — | none | — | 0/16 | 0/8 | 1 |
| nemotron-3-ultra | tara | cte | 0 | 2,147 | 39,039 | 3,148,345 | verify+answer | 244.53 s | 15/16 | 7/8 | 0 |
| nemotron-3-ultra | tara | posix | 0 | 2,703 | 39,189 | 3,892,873 | verify+answer | 109.76 s | 14/16 | 6/8 | 0 |
| nemotron-35-super-vl | tara | cte | 0 | 2,677 | 73,625 | 4,071,985 | verify+answer | 834.65 s | 15/16 | 7/8 | 0 |
| nemotron-35-super-vl | tara | posix | 0 | 1,925 | 72,748 | 3,263,875 | verify+answer | 407.54 s | 14/16 | 6/8 | 0 |
| nvidia_nemotron-3-super-120b | sophia | cte | 1 | 54 | 0 | 0 | none | — | 0/16 | 0/8 | 0 |
| nvidia_nemotron-3-super-120b | sophia | posix | 1 | 72 | 0 | 487 | none | — | 0/16 | 0/8 | 0 |
| openai_gpt-oss-120b | sophia | cte | 0 | 1,002 | 9,064 | 1,333,220 | verify+answer | 63.43 s | 5/16 | 1/8 | 0 |
| openai_gpt-oss-120b | tara | cte | 0 | 145 | 9,237 | 626,972 | verify+answer | 12.89 s | 4/16 | 0/8 | 0 |
| openai_gpt-oss-120b | sophia | posix | 0 | 999 | 13,830 | 1,362,660 | verify+answer | 241.05 s | 10/16 | 3/8 | 0 |
| openai_gpt-oss-120b | tara | posix | 124 | 2,712 | — | — | verify | 462.95 s | 0/16 | 0/8 | 0 |
| openai_gpt-oss-20b | sophia | cte | 0 | 249 | 22,308 | 1,177,863 | verify | fails (1) | 0/16 | 0/8 | 0 |
| openai_gpt-oss-20b | tara | cte | 0 | 174 | 19,386 | 1,108,371 | none | — | 0/16 | 0/8 | 0 |
| openai_gpt-oss-20b | sophia | posix | 1 | 108 | 3,472 | 527,203 | none | — | 0/16 | 0/8 | 0 |
| openai_gpt-oss-20b | tara | posix | 0 | 186 | 13,128 | 917,216 | none | — | 0/16 | 0/8 | 0 |

| model | score cte | score posix | discovery cte | discovery posix | wall cte (s) | wall posix (s) | output tokens cte | output tokens posix |
|---|---|---|---|---|---|---|---|---|
| Mistral-Large-3-675B-Instruct-2512 (metis) | 0/16 | 0/16 | 0/8 | 0/8 | 35 | 36 | 448 | 448 |
| arcee-ai_Trinity-Large-Thinking-W4A16 (sophia) | 0/16 | 0/16 | 0/8 | 0/8 | 75 | 48 | 0 | 0 |
| beam-1.0-fp8 (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 255 | 2,710 | 11,868 | — |
| ergo (minerva) | 0/16 | 0/16 | 0/8 | 0/8 | 1,900 | 2,126 | 0 | 0 |
| ergo (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 2,720 | 2,713 | — | — |
| gemma-4-31B-it (metis) | 5/16 | 11/16 | 0/8 | 3/8 | 931 | 2,439 | 19,989 | 19,776 |
| google_gemma-4-26B-A4B-it (sophia) | 0/16 | 0/16 | 0/8 | 0/8 | 77 | 47 | 0 | 0 |
| google_gemma-4-31B-it (sophia) | 0/16 | 8/16 | 0/8 | 1/8 | 1,430 | 1,313 | 35,323 | 10,462 |
| google_gemma-4-31B-it-262k (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 2,719 | 2,712 | — | — |
| google_gemma-4-E4B-it (sophia) | 0/16 | 0/16 | 0/8 | 0/8 | 50 | 137 | 596 | 9,765 |
| gpt-oss-120b (metis) | 8/16 | 0/16 | 2/8 | 0/8 | 1,025 | 2,713 | 17,997 | — |
| inkling-2-small (minerva) | 0/16 | 0/16 | 0/8 | 0/8 | 98 | 2,717 | 379 | — |
| inkling-2-small (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 2,731 | 2,723 | — | — |
| inkling-bf16 (tara) | 14/16 | 0/16 | 6/8 | 0/8 | 2,524 | 2,714 | 16,874 | — |
| mistral-large-4 (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 2,714 | 2,710 | — | — |
| mistral-large-4-nvfp4 (minerva) | 0/16 | 0/16 | 0/8 | 0/8 | 2,717 | 2,715 | — | — |
| muse-spark-bf16 (minerva) | 16/16 | 0/16 | 8/8 | 0/8 | 2,714 | 2,712 | — | — |
| muse-spark-bf16 (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 2,712 | 2,723 | — | — |
| nemotron-3-ultra (tara) | 15/16 | 14/16 | 7/8 | 6/8 | 2,147 | 2,703 | 39,039 | 39,189 |
| nemotron-35-super-vl (tara) | 15/16 | 14/16 | 7/8 | 6/8 | 2,677 | 1,925 | 73,625 | 72,748 |
| nvidia_nemotron-3-super-120b (sophia) | 0/16 | 0/16 | 0/8 | 0/8 | 54 | 72 | 0 | 0 |
| openai_gpt-oss-120b (sophia) | 5/16 | 10/16 | 1/8 | 3/8 | 1,002 | 999 | 9,064 | 13,830 |
| openai_gpt-oss-120b (tara) | 4/16 | 0/16 | 0/8 | 0/8 | 145 | 2,712 | 9,237 | — |
| openai_gpt-oss-20b (sophia) | 0/16 | 0/16 | 0/8 | 0/8 | 249 | 108 | 22,308 | 3,472 |
| openai_gpt-oss-20b (tara) | 0/16 | 0/16 | 0/8 | 0/8 | 174 | 186 | 19,386 | 13,128 |
