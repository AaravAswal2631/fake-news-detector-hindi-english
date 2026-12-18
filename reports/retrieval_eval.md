# Are the search matches the same claim?

Hand-judged by one rater (the code's author), so treat the numbers as a careful sample and not as a benchmark. `same` = the same specific claim; `same event` = same event, different claim (counted as wrong).

| similarity band | judged | same claim | same event only | precision (same claim) |
|---|---|---|---|---|
| en 0.30-0.40 | 7 | 0 | 0 | 0% |
| en 0.40-0.50 | 7 | 0 | 0 | 0% |
| en 0.50-0.60 | 7 | 1 | 1 | 14% |
| en 0.60-0.70 | 7 | 5 | 1 | 71% |
| en 0.70-0.85 | 7 | 7 | 0 | 100% |
| en 0.85-1.01 | 7 | 7 | 0 | 100% |
| hi 0.30-0.40 | 7 | 0 | 0 | 0% |
| hi 0.40-0.50 | 7 | 1 | 0 | 14% |
| hi 0.50-0.60 | 7 | 1 | 0 | 14% |
| hi 0.60-0.70 | 6 | 1 | 2 | 17% |
| hi 0.70-0.85 | 2 | 2 | 0 | 100% |

At similarity >= 0.6: 22 of 29 judged matches were the same claim (76%).

At similarity >= 0.7: 16 of 16 judged matches were the same claim (100%).

## How often does a text get a match at all?

Share of test-split texts (not in the index) whose best match reaches the threshold.

| source | texts | >= 0.5 | >= 0.6 | >= 0.7 |
|---|---|---|---|---|
| bsakash_real | 769 | 1.6% | 0.5% | 0.0% |
| constraint_en | 1497 | 9.3% | 4.1% | 2.1% |
| constraint_hi | 876 | 1.7% | 0.5% | 0.2% |
| ifnd | 900 | 3.7% | 0.4% | 0.0% |
