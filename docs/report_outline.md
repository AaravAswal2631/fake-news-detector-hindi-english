# Report outline (about 25 to 30 pages)

Each section lists what to write and which file in this repository holds the evidence. Numbers below are the ones produced by the project's own code; copy them from the linked files, do not retype from memory. **Two things to confirm with your faculty before writing: the SRM report template, and the citation style (IEEE was assumed).**

## Front matter
Title page, certificate, declaration, acknowledgements, abstract (150 to 200 words), contents, lists of figures and tables.

**Abstract, in one paragraph:** a Hindi and English misinformation detector built from five labelled sources; fine-tuned MuRIL reaches 0.945 macro-F1 on held-out data from the training sources, but only 0.58 on a different source (LIAR2), and a leave-one-source-out test shows it partly learned each source's writing style. We report this openly, add a "not sure" answer, word explanations and a similar-fact-check search, and ship them in a website.

## 1. Introduction (2 pages)
- Problem: misinformation in Hindi and English; why Hindi is under-served.
- Objectives (state as testable): (1) a binary classifier for short Hindi/English claims; (2) honest evaluation beyond a random split; (3) calibrated confidence with an "Uncertain" answer; (4) explanations; (5) a working demo.
- Scope: short claims and headlines, not long articles; the system measures resemblance to known misinformation, not truth.
- Contributions: a leave-one-source-out and cross-dataset evaluation, a documented shortcut (source style, and "Reuters" in ISOT), calibration analysis, an explanation method checked for faithfulness, a verified fact-check retrieval.

## 2. Literature review (3 pages)
Cover: classical text classification for fake news; LIAR and LIAR2; ISOT and its known issues; CONSTRAINT-2021; IFND; X-Fact; multilingual transformers (mBERT, XLM-R, MuRIL); explainability (LIME, occlusion); calibration (Guo et al. 2017); shortcut learning. **Find and read each paper yourself before citing it.** The dataset papers named in `src/fnd/data/sources.py` and the web "About" page are a starting list; add 8 to 12 more.

## 3. Data (4 pages)
- 11 candidate sources, 5 used for training, 3 kept only for outside testing, 3 rejected with reasons (licence, quality): [docs/data_audit_findings.md](data_audit_findings.md), [reports/data_audit.md](../reports/data_audit.md).
- Cleaning steps and why each exists (final full stop removal, URL and emoji removal, language filter): [docs/dataset_build_findings.md](dataset_build_findings.md).
- Splits: train 26,711, validation 5,724, test 5,722; stratified by (language, source, label). State plainly that the split is random, not by website.
- The known weakness: source predicts the label (purity 0.90 Hindi, 0.77 English); style-only AUC 0.76 Hindi and 0.63 English. Real texts are headlines, fake texts are fact-checked claims.
- Table: sources, language, size, licence, role.
- Licences: several are research-use only; say so.

## 4. Methods (5 pages)
- Metrics and why: macro-F1, ROC-AUC, confusion matrix, calibration error (ECE).
- Baselines: majority, style-only, word TF-IDF + logistic regression, character n-gram + linear SVM; stop-word removal hurt (explain): [docs/classical_findings.md](classical_findings.md).
- Transformers: MuRIL and XLM-R, custom training loop, class-weighted loss, learning rate 2e-5, batch 16, 3 epochs, bfloat16, 3 seeds, best epoch by validation macro-F1; model revisions pinned in `config.yaml`.
- Extra evaluations: leave-one-source-out, cross-lingual, cross-dataset, ISOT leakage test, calibration, error analysis.
- Explanations: occlusion (default) and LIME; how faithfulness was measured.
- Retrieval: character n-gram TF-IDF over 48,076 ClaimReview claims; how precision was hand-judged.
- Software design: figure of the pipeline (clean, language check, model, threshold, explanation, search).

## 5. Results (6 pages)
Put each table next to a one-sentence reading. Evidence: [reports/transformer_results.md](../reports/transformer_results.md) and the Results page of the website, which reads these files.
1. Model comparison (own test split vs LIAR2 vs ISOT vs X-Fact Hindi): MuRIL 0.945, XLM-R 0.943, char SVM 0.902 on own test; LIAR2 about 0.58 / 0.56 / 0.57; ISOT about 0.40 / 0.39 / 0.41. Source-only oracle: 0.811.
2. Leave-one-source-out: accuracy seen vs held out (0.92 to 0.98 vs 0.22 to 0.75).
3. Cross-lingual: MuRIL hi to en 0.77, en to hi 0.77; XLM-R hi to en 0.61; classical about chance.
4. ISOT: the rule "contains Reuters means real" scores 0.993.
5. Calibration: ECE 0.026 on own test, 0.257 on LIAR2, 0.477 on ISOT; threshold sweep.
6. Explanation faithfulness: top-3 word deletion flips the answer 76% (occlusion) vs about 10% for random words; only 38.5% of texts have a clear driver.
7. Retrieval: 16 of 16 same claim at 70% similarity or above, 22 of 29 at 60% or above (one rater, 71 pairs).
8. Error analysis: 271 errors in 5,722 test texts; 147 wrong in all six models.

## 6. System and demo (2 pages)
Architecture, API, safety measures for the link feature (SSRF protection), privacy, screenshots of the Detector in English and Hindi: [docs/stage7_findings.md](stage7_findings.md). Include one confident wrong answer as a figure.

## 7. Discussion (2 pages)
The headline finding: high in-domain score, poor transfer, because the model learned how texts look. What each experiment taught. What a better dataset would look like (same topics, same style, both labels, many sources).

## 8. Limitations, ethics and risks (1 page)
Summarise [docs/limitations_and_risks.md](limitations_and_risks.md).

## 9. Conclusion and future work (1 page)
Future work (honest, ranked): hand-collected balanced test set (about 200 items, with about 100 locked away unseen); cross-lingual retrieval with a multilingual sentence model (needs a 400 to 500 MB download); source-balanced training; evidence-based checking against retrieved sources.

## References
IEEE style (to be confirmed). Dataset papers, model papers, library papers (scikit-learn, PyTorch, Transformers, LIME, FastAPI).

## Appendices
A. Environment and pinned versions ([reports/environment.json](../reports/environment.json)). B. How to reproduce each stage (the README commands). C. Full result tables. D. Test list (340 tests). E. Website screenshots.

## Writing plan (suggested)
Write sections 3, 4 and 5 first (they follow the stage findings files almost directly), then 6, then 1, 2, 7, 9, and the abstract last.
