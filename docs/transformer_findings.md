# Stage 4 findings: MuRIL and XLM-R, and leave-one-source-out

Numbers: `reports/transformer_results.md` (3 seeds each), `reports/loso_results.md` and the per-run
JSON files in `reports/transformers/` and `reports/loso/`. Settings are in `config.yaml`
(3 epochs, learning rate 2e-5, batch 16, 128 tokens, bfloat16, class-weighted loss, seeds 42/43/44).
The best epoch was chosen on validation macro-F1; the test and outside sets were read once, at the end.

## 1. Main results (mean ± spread over 3 seeds)

| | our test F1 | Hindi F1 | English F1 | LIAR2 F1 / AUC | ISOT F1 / AUC | X-Fact recall |
|---|---|---|---|---|---|---|
| best classical (char n-gram + SVM) | 0.902 | 0.893 | 0.906 | 0.568 / 0.644 | 0.414 / 0.540 | 0.874 |
| **MuRIL** | **0.945 ± 0.000** | 0.948 | 0.943 | 0.581 ± 0.012 / 0.702 | 0.396 ± 0.037 / 0.767 ± 0.079 | 0.944 |
| XLM-R | 0.943 ± 0.001 | 0.943 | 0.942 | 0.562 ± 0.015 / 0.681 | 0.388 ± 0.053 / 0.737 ± 0.077 | 0.937 |

- In-domain the transformers beat the best baseline by about 4 points (0.945 vs 0.902), and the seed-to-seed
  spread is far smaller than that gap. MuRIL and XLM-R are effectively tied (0.002 apart), so we cannot
  claim MuRIL is better; we use it only because its mean validation F1 was higher (a rule fixed before
  looking at any LOSO result).
- Hindi and English scores are almost equal, so the model is not much worse in one language.
- Outside our data, F1 did **not** improve (LIAR2 about 0.57, ISOT about 0.39). On LIAR2 MuRIL still calls
  about 4,000 of 6,000 real claims fake; on ISOT 18,000 to 20,000 of 20,922 real articles.
- Ranking improved somewhat: AUC rose from 0.64 to 0.70 (LIAR2) and 0.54 to 0.75 (ISOT). The models place
  fake texts above real ones more often than chance on unfamiliar data, but the 0.5 cut-off does not fit
  those sources. ISOT AUC varies a lot between seeds (± 0.08), so differences there are not reliable.
- Validation F1 was still rising at epoch 3 in all six runs (best epoch = last), so more epochs might add a
  little in-domain. We did not tune this, to keep the comparison simple.
- X-Fact recall (0.94) is only a sanity check: that set has no real texts.

## 2. Leave-one-source-out (MuRIL, one seed, vs the classical baseline)

Trained without the source, tested on every row of it. "seen" = accuracy on that source's test rows when it
was in training.

| held-out source | label mix | seen (acc) | unseen acc | unseen macro-F1 / AUC | classical unseen acc / F1 |
|---|---|---|---|---|---|
| constraint_hi | 27% fake | 0.922 | 0.659 | 0.652 / 0.870 | 0.658 / 0.646 |
| constraint_en | 45% fake | 0.952 | 0.584 | 0.571 / 0.759 | 0.599 / 0.598 |
| claimreview | 95% fake | 0.928 | 0.678 | 0.494 / 0.735 | 0.504 / 0.395 |
| bsakash_real | all real | 0.982 | 0.749 | not defined | 0.553 |
| ifnd | all real | 0.963 | **0.219** | not defined | 0.162 |

What this shows:

1. **Every source loses 20 to 75 points when it is held out.** The in-domain 0.945 is mostly the model
   recognising the sources it was trained on. This is the clearest evidence in the project that the
   random-split score overstates real-world ability.
2. **The transformer is not much more robust than the baseline.** Differences are small and go both ways
   (the classical model is slightly better on Constraint English F1). Fine-tuning a bigger model raised
   in-domain accuracy but did not fix the shortcut.
3. **IFND is the worst case**: 78% of its real headlines are called fake once IFND is not in training.
   IFND supplies most English real headlines, so without it the model has little idea what real English
   news looks like.
4. **Some real signal remains**: the AUC on unseen Constraint sets is 0.76 (English) and 0.87 (Hindi), well
   above 0.5. The models rank better than they classify, which points to threshold and calibration
   problems (Stage 6 and the "Uncertain" band) rather than to no signal at all.
5. Constraint English and Hindi are the only sources with both labels, so they are the cleanest tests; they
   are also COVID-only, so topic shift adds to the drop and we cannot separate the two effects.

## 3. Limits (state these in the report)

- LOSO used one seed; the main runs used three. Single-run differences of a few points (for example
  MuRIL vs classical on Constraint) should not be over-read.
- For one-label sources accuracy is just recall of that label, so the numbers are not comparable to F1.
- LIAR2 is a different task (truthfulness of political statements), so part of its failure is task mismatch.
- No hyper-parameter search was done; the settings are standard defaults.

## 4. What this means for the project

- Report the in-domain score (0.945) only together with the LIAR2, ISOT and LOSO numbers.
- The app must say clearly that it learns the style of fact-checked claims and headlines, not truth, and it
  must show an "Uncertain" result rather than forcing a verdict.
- Stage 5 should include: calibration and a threshold chosen on data from other sources, error analysis of
  the confident mistakes, and the similar-claims retrieval (which does not depend on source style).
- Our own hand-collected test set would be the most honest measure of all. It is still missing.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -I -m fnd.train_transformer --model muril    # about 40 min, 3 seeds
.\.venv\Scripts\python.exe -I -m fnd.train_transformer --model xlmr     # about 55 min, 3 seeds
.\.venv\Scripts\python.exe -I -m fnd.train_transformer --aggregate
.\.venv\Scripts\python.exe -I -m fnd.loso                               # about 55 min
```

Weights (about 6 GB) are in `models/transformers/` and are not committed.
