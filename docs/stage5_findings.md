# Stage 5 findings: cross-lingual, ISOT leakage, calibration, error analysis

Numbers come from `reports/crosslingual.md`, `reports/isot_leakage.md`, `reports/calibration.md` (with
`calibration_reliability.png`) and `reports/error_analysis.md`. "Ensemble" = the average probability of the
six fine-tuned models (3 MuRIL + 3 XLM-R seeds).

## 1. Cross-lingual: does it transfer between Hindi and English?

Trained on one language only (one seed), tested on the test rows of both. Macro-F1 / ROC-AUC.

| model | trained on | Hindi test | English test |
|---|---|---|---|
| char n-gram SVM | Hindi only | 0.903 / 0.969 | 0.349 / 0.643 |
| char n-gram SVM | English only | 0.465 / 0.690 | 0.911 / 0.968 |
| MuRIL | Hindi only | 0.942 / 0.985 | 0.766 / 0.850 |
| MuRIL | English only | 0.767 / 0.902 | 0.944 / 0.984 |
| XLM-R | Hindi only | 0.938 / 0.982 | 0.611 / 0.825 |
| XLM-R | English only | 0.764 / 0.881 | 0.948 / 0.986 |

- The classical model does not transfer at all (about chance), as expected: it has no shared vocabulary.
- The multilingual transformers do transfer partly (F1 0.61 to 0.77, AUC 0.83 to 0.90), so they carry some
  language-independent signal. A Hindi-only model is still much worse on English than an English-trained one
  (0.77 vs 0.94 for MuRIL).
- MuRIL transfers better than XLM-R in the Hindi-to-English direction (0.77 vs 0.61); in the other direction
  they are equal. One seed each, so do not over-read a 0.15 gap.
- Caveat: the two languages come from different datasets, except the ClaimReview fact-checker feed, which
  has both. Part of the transfer may be shared fact-checker wording rather than language-independent meaning.

## 2. ISOT leakage: what "99%" means

- Reuters appears in 99.8% of real ISOT articles and 1.2% of fake ones. **A rule with no learning
  ("contains Reuters, so real") scores 0.993 accuracy.**
- Word-TF-IDF logistic regression trained on ISOT gets 0.99 macro-F1 inside ISOT but only **0.32 to 0.43 on our
  test split and 0.42 to 0.48 on LIAR2** (AUC 0.54 to 0.61: about chance).
- Deleting "Reuters" and the dateline lowers the in-ISOT score only slightly (0.993 to 0.975 for the first 60 words).
  The model switches to other wire-service wording: "said", "said on Tuesday", "U.S." for real; "via",
  "read more", "featured image", "just", "this" for fake. Removing one leak reveals the next.
- Lesson for the report: any paper-style accuracy near 99% on ISOT measures publisher style, not truth.
  Our own in-domain score (0.945) deserves the same caution, which is why we report it next to LIAR2, ISOT and
  leave-one-source-out.

## 3. Calibration and the "Uncertain" band

Confidence = probability of the answer the model gives (0.5 to 1). ECE = average gap between confidence and
real accuracy.

| data | accuracy | mean confidence | ECE (raw / after temperature) | confident (>=0.9) and wrong |
|---|---|---|---|---|
| our test split | 0.953 | 0.974 | 0.026 / 0.011 | 2.5% |
| X-Fact Hindi (fake only) | 0.949 | 0.970 | 0.026 / 0.009 | 2.1% |
| LIAR2 | 0.651 | 0.907 | **0.257** / 0.225 | **21.2%** |
| ISOT | 0.480 | 0.958 | **0.477** / 0.453 | **42.9%** |

- On data like the training sources the ensemble is well calibrated (and temperature scaling, T = 1.40 fitted
  on validation, improves it). **On other sources it is badly overconfident**: 96% sure, 48% right on ISOT.
  Temperature scaling barely helps, because the problem is the shift, not the scale.
- Averaging six models gives a small gain over one model in-domain (accuracy 0.953 vs 0.946, ECE 0.026 vs 0.043)
  and no useful gain under shift. Disagreement between the six models is no better than confidence at spotting
  errors (AUC 0.88 vs 0.90 in-domain; 0.65 vs 0.66 on LIAR2).
- **A threshold chosen on validation does nothing.** For 95% accuracy on the answered validation texts the
  ensemble needs tau = 0.5, so the "Uncertain" band would never fire, and it would not fire on LIAR2 or ISOT.
- Stricter thresholds do trade coverage for accuracy (share answered / accuracy on those):

| tau | our test | LIAR2 | ISOT |
|---|---|---|---|
| 0.5 | 1.00 / 0.953 | 1.00 / 0.651 | 1.00 / 0.480 |
| 0.9 | 0.92 / 0.973 | 0.71 / 0.702 | 0.87 / 0.505 |
| 0.99 | 0.87 / 0.984 | 0.51 / 0.751 | 0.75 / 0.555 |
| 0.995 | 0.80 / 0.990 | 0.28 / 0.829 | 0.54 / 0.658 |

  Even at 0.995 the accuracy on ISOT is only 0.66. Confidence carries some information (error-detection AUC
  0.66 to 0.75 under shift) but it cannot make the model safe on unfamiliar sources. The probabilities of
  these models top out near 0.997 (bfloat16), so thresholds above that answer nothing.
- Consequence for the app (decide in Stage 7): use a strict band such as tau = 0.99, show the confidence honestly,
  and always say the model judges how a text *looks*, not whether it is true. Because tau would be chosen after
  seeing LIAR2, LIAR2 can no longer serve as an unbiased test for that setting.

## 4. Error analysis (ensemble, our test split: 271 of 5,722 wrong)

- **147 of the 271 errors are wrong in all six models.** These are either label noise or genuinely ambiguous
  texts. We read the examples but did not verify them against the original fact-checks, so they are candidates,
  not proven label errors.
- Accuracy by source on our split: IFND 0.971, Constraint English 0.960, BSAkash 0.984, ClaimReview English
  0.924, Constraint Hindi 0.927. The hardest cases are Constraint Hindi (7% errors in both directions) and
  ClaimReview, where **42% of English "real" (true-rated) claims are called fake**. There are very few true-rated
  claims in ClaimReview (Hindi has only 4 in training), so that Hindi figure rests on a handful of rows.
- The model learned that **a fact-check-style claim means fake**. Typical confident mistakes: "A Trump caravan
  blocked access to a polling place in California" and "The Trump administration certified that Iran was
  complying with the nuclear deal" (both labelled real) are called fake with 99.6% probability.
- **LIAR2** accuracy is 0.651: 71.5% of real claims are called fake, and only 12.1% of fake ones are called real.
  The confident mistakes on real LIAR2 claims are almost all of the form "Photo shows...", "Video showed...",
  "Images show..." (viral-media claims that fact-checkers rated true). Words most typical of those mistakes are
  politicians' names (Trump, Obama, Clinton, McCain, Bush). The label in our training data means "a fact-checker
  examined this and found it false", and this wording is what the model keys on.
- The confident mistakes in the other direction look like plain news sentences ("Says legislative debate of
  airport pat-down procedures initiated federal changes...") but also include some obviously false items
  ("Moderna chief medical officer admits: mRNA alters DNA"): the model is not reading content.
- On LIAR2 accuracy falls as texts get longer (0.715 for up to 8 words, 0.562 above 30 words); on our own split
  it is flat (0.91 to 0.97). The longer texts there are further from the training distribution.
- Short texts (up to 8 words) are the weakest group on our own split (0.913).

## 5. What we conclude and what we must say in the report

1. The system is a classifier of *how a text looks* (fact-checked claim vs news headline), and it is excellent
   at that. It is not a fact-checker.
2. Honest headline numbers: 0.945 macro-F1 on a random split of our data, 0.58 on LIAR2, 0.40 on ISOT, and a
   20 to 75 point accuracy drop when a source is held out (Stage 4).
3. The "Uncertain" band helps a little and costs a lot of coverage; it cannot catch a source shift.
4. Because the shortcut is mostly in the data (fake = fact-checked claims, real = headlines), the biggest remaining
   improvement would come from data: real claims from fact-checkers (true-rated), and fake items from news
   headline sources. We have few of the first, and none of the second.
5. Stage 6 should therefore lean on the parts that do not depend on style: showing similar fact-checked claims
   from ClaimReview, and explaining which words drove the answer (LIME), so users see *why*.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -I -m fnd.crosslingual      # about 35 min on the GPU
.\.venv\Scripts\python.exe -I -m fnd.isot_leakage      # about 4 min, CPU
.\.venv\Scripts\python.exe -I -m fnd.calibration       # about 1 min (scores the validation split with the saved weights)
.\.venv\Scripts\python.exe -I -m fnd.error_analysis    # seconds
```
