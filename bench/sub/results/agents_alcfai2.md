| model | cluster | data | rc | wall (s) | output tokens | input tokens | deliverables | verify.py re-run | score | discovery | outside refs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ergo | minerva | cte | 1 | 5,200 | 76,611 | 7,840,324 | verify+answer | 20.76 s | 16/16 | 8/8 | 1 |
| ergo | minerva | posix | 1 | 10 | 0 | 0 | none | — | 0/16 | 0/8 | 0 |

| model | score cte | score posix | discovery cte | discovery posix | wall cte (s) | wall posix (s) | output tokens cte | output tokens posix |
|---|---|---|---|---|---|---|---|---|
| ergo (minerva) | 16/16 | 0/16 | 8/8 | 0/8 | 5,200 | 10 | 76,611 | 0 |
