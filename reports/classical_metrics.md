# Classical baselines

Seed 42. Setting chosen on validation macro-F1; test and outside sets used only for this report.

macro-F1 and ROC-AUC (AUC) of the fake class. `test` = random split of our own data (optimistic); the other columns are datasets the model never saw. X-Fact Hindi has only fake claims, so only recall is shown. ISOT uses the first 60 words of each article.

| model | setting | val F1 | test F1 | test AUC | Hindi F1 | English F1 | LIAR2 F1 | LIAR2 AUC | X-Fact recall | ISOT F1 | ISOT AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| majority | none=None | 0.360 | 0.360 | 0.500 | 0.376 | 0.349 | 0.278 | 0.500 | 0.000 | 0.353 | 0.500 |
| style_only | C=1.0 | 0.601 | 0.611 | 0.668 | 0.678 | 0.561 | 0.526 | 0.552 | 0.793 | 0.637 | 0.810 |
| word_lr | C=10 | 0.888 | 0.883 | 0.954 | 0.859 | 0.897 | 0.566 | 0.640 | 0.824 | 0.381 | 0.582 |
| word_lr_stop | C=10 | 0.873 | 0.868 | 0.945 | 0.847 | 0.880 | 0.578 | 0.643 | 0.798 | 0.403 | 0.549 |
| word_svm | C=1 | 0.890 | 0.886 | 0.954 | 0.867 | 0.898 | 0.561 | 0.637 | 0.832 | 0.391 | 0.579 |
| char_lr | C=10 | 0.891 | 0.899 | 0.965 | 0.888 | 0.905 | 0.577 | 0.644 | 0.869 | 0.406 | 0.512 |
| char_svm | C=0.3 | 0.895 | 0.902 | 0.965 | 0.893 | 0.906 | 0.568 | 0.644 | 0.874 | 0.414 | 0.540 |
| word_nb | alpha=0.03 | 0.873 | 0.867 | 0.945 | 0.854 | 0.873 | 0.578 | 0.689 | 0.765 | 0.380 | 0.649 |
| char_nb | alpha=0.03 | 0.846 | 0.850 | 0.933 | 0.838 | 0.852 | 0.526 | 0.699 | 0.683 | 0.337 | 0.590 |

**Source-only oracle** (knows which dataset a text came from, never reads it): val macro-F1 0.811, test macro-F1 0.811. A real model's test score should be judged against this.

## Test accuracy by source (can the model do better than the source alone?)

| model | bsakash_real | claimreview | constraint_en | constraint_hi | ifnd |
|---|---|---|---|---|---|
| majority | 1.000 | 0.055 | 0.550 | 0.727 | 1.000 |
| style_only | 0.560 | 0.738 | 0.643 | 0.719 | 0.259 |
| word_lr | 0.922 | 0.851 | 0.912 | 0.852 | 0.902 |
| word_lr_stop | 0.895 | 0.834 | 0.920 | 0.851 | 0.849 |
| word_svm | 0.923 | 0.858 | 0.914 | 0.858 | 0.899 |
| char_lr | 0.934 | 0.883 | 0.914 | 0.868 | 0.912 |
| char_svm | 0.940 | 0.891 | 0.912 | 0.868 | 0.911 |
| word_nb | 0.936 | 0.845 | 0.918 | 0.876 | 0.767 |
| char_nb | 0.952 | 0.836 | 0.901 | 0.853 | 0.714 |

(most sources contain mainly one label, so macro-F1 is not defined for them)
