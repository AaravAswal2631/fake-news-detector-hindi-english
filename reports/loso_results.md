# Leave-one-source-out

Model: muril (one seed) and the best classical baseline (char n-gram + Linear SVM). Each row: trained WITHOUT that source, tested on all of it.

`seen` = the same transformer's accuracy on that source's test rows when the source WAS in training (from the main run). A big drop from `seen` to `unseen` means the model relied on the source. For one-label sources accuracy equals recall of that label; macro-F1 and AUC exist only where both labels are present.

| held-out source | rows | fake share | seen (acc) | unseen acc | unseen macro-F1 | unseen AUC | classical unseen acc | classical unseen macro-F1 |
|---|---|---|---|---|---|---|---|---|
| constraint_hi | 5841 | 0.27 | 0.922 | 0.659 | 0.652 | 0.870 | 0.658 | 0.646 |
| constraint_en | 9986 | 0.45 | 0.952 | 0.584 | 0.571 | 0.759 | 0.599 | 0.598 |
| claimreview | 11200 | 0.95 | 0.928 | 0.678 | 0.494 | 0.735 | 0.504 | 0.395 |
| bsakash_real | 5130 | 0.00 | 0.982 | 0.749 | - | - | 0.553 | - |
| ifnd | 6000 | 0.00 | 0.963 | 0.219 | - | - | 0.162 | - |
