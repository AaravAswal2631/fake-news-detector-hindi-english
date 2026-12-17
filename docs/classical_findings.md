# Stage 3 findings: classical baselines

Numbers: `reports/classical_metrics.md` (full table) and `.json`. Seed 42. Each model's one setting was
chosen on the validation split; the test split and outside datasets were only used for reporting.

## Headline table (macro-F1; AUC in brackets where useful)

| model | our test split | Hindi | English | LIAR2 (outside) | ISOT (outside) | X-Fact Hindi recall |
|---|---|---|---|---|---|---|
| always "real" (majority) | 0.360 | 0.376 | 0.349 | 0.278 | 0.353 | 0.000 |
| style only (no words) | 0.611 | 0.678 | 0.561 | 0.526 | 0.637 | 0.793 |
| word TF-IDF + Logistic Regression | 0.883 | 0.859 | 0.897 | 0.566 (AUC 0.64) | 0.381 | 0.824 |
| word TF-IDF + Linear SVM | 0.886 | 0.867 | 0.898 | 0.561 | 0.391 | 0.832 |
| char n-gram + Logistic Regression | 0.899 | 0.888 | 0.905 | 0.577 (AUC 0.64) | 0.406 | 0.869 |
| **char n-gram + Linear SVM** | **0.902** | 0.893 | 0.906 | 0.568 | 0.414 | 0.874 |
| word + Naive Bayes | 0.867 | 0.854 | 0.873 | 0.578 (AUC 0.69) | 0.380 | 0.765 |
| char + Naive Bayes | 0.850 | 0.838 | 0.852 | 0.526 (AUC 0.70) | 0.337 | 0.683 |
| (word LR without stop words) | 0.868 | 0.847 | 0.880 | 0.578 | 0.403 | 0.798 |

Source-only oracle (knows only which dataset a text came from, never reads it): **0.811**.

## What this says

1. **On our own split the best baseline reaches 0.90.** Character n-grams beat word n-grams by about
   1.5 points, and the Hindi gap closes the most (0.867 to 0.893), as expected: Hindi suffixes and
   spelling variants split words, characters absorb that. Naive Bayes is the weakest.
2. **But the source alone gives 0.81 of that.** Reading the text adds only about 9 points over a
   guesser that never reads it. This is the Stage 2 warning confirmed with numbers.
3. **Outside our data the models fail.** On LIAR2 (political claims) macro-F1 falls to about 0.57 and
   AUC to about 0.64, barely above chance. On ISOT (full news articles, first 60 words) F1 is about
   0.4 and AUC 0.51 to 0.65. The confusion matrices show why: the word-LR model labels 19,303 of 20,922
   real ISOT articles as fake, and 4,019 of 5,999 real LIAR2 claims as fake. Anything that does not look
   like our "real headlines" is called fake. The models learned our sources, not truth.
4. **The only fair in-source signal** is the Constraint datasets, where fake and real come from the
   same collection: accuracy 0.85 to 0.92 there. It is the number closest to "reads the text", but
   those datasets are COVID-specific and have their own style differences.
5. **X-Fact recall of 0.82 to 0.87** looks good but proves little: it contains only fake claims, and a
   model that calls every claim-shaped text fake would score the same. Treat it as a sanity check only.
6. **Stop-word removal hurt** (0.883 to 0.868 test). Small function words and endings carry style
   signal here, and stop words are kept in the later experiments.
7. **Style-only (0.61) and majority (0.36)** are the floor. Any model must be judged against the 0.811
   oracle, not against 0.5.

## Consequences for the next stages

- **Do not quote 0.90 as the project's accuracy.** Report it as "in-domain", next to the LIAR2 and
  ISOT numbers, and say plainly that the classical baselines do not generalise.
- Stage 4 (MuRIL, XLM-R) must be judged on the same outside sets. A pretrained transformer may
  generalise better, but it may also learn the same source shortcuts; we will find out, not assume.
- Stage 5 should add leave-one-source-out training, which is the direct test of the problem found here.
- LIAR2's labels (truthfulness of political statements) differ from "fact-checkers picked this claim",
  so some of that failure is a task mismatch, not only shortcut learning. We say this in the report and
  do not blame it all on shortcuts.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -I -m fnd.train_classical   # about 4 minutes, saves models/classical/ (not committed)
```
