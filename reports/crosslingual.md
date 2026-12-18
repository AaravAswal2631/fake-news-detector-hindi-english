# Cross-lingual test

Trained on one language only, tested on the test rows of each language (one seed). `both` = the normal model trained on Hindi + English (main runs, seed-averaged for transformers).

| model | trained on | Hindi test F1 | Hindi AUC | English test F1 | English AUC |
|---|---|---|---|---|---|
| char_svm | hi only | 0.903 | 0.969 | 0.349 | 0.643 |
| char_svm | en only | 0.465 | 0.690 | 0.911 | 0.968 |
| muril | hi only | 0.942 | 0.985 | 0.766 | 0.850 |
| muril | en only | 0.767 | 0.902 | 0.944 | 0.984 |
| xlmr | hi only | 0.938 | 0.982 | 0.611 | 0.825 |
| xlmr | en only | 0.764 | 0.881 | 0.948 | 0.986 |
| muril | both | 0.948 | 0.987 | 0.943 | 0.984 |
| xlmr | both | 0.943 | 0.986 | 0.942 | 0.985 |
| char_svm | both | 0.893 | 0.964 | 0.906 | 0.966 |
