# Viva questions and answers

Answers are short on purpose: say them in your own words. Where a number appears, it comes from the file named in brackets. If you are asked something outside this list, say what you did and did not test; that is always a good answer.

## The project
**1. What does your system do?**
It takes a short Hindi or English headline, post or link and says "likely fake", "likely real" or "not sure", with a confidence, highlighted words that influenced it, and similar claims that fact-checkers already rated.

**2. Does it detect fake news?**
Not exactly. It estimates whether a text *resembles* known false claims or real headlines. It does not check facts. I state this on every page of the site.

**3. Why short claims and not full articles?**
Public Hindi data with reliable labels is mostly short (claims, posts, headlines), and forwards spread as short text. Long articles would need different data and evidence checking, which is future work.

**4. Why Hindi and English together?**
Both are widely used online in India, and MuRIL and XLM-R handle both. It also let me test cross-lingual transfer.

## Data
**5. Which datasets did you use?**
Training: CONSTRAINT-2021 (Hindi and English), Hindi Fake News Detection Dataset, IFND, and fact-checked claims from the Google ClaimReview feed. Outside testing only: LIAR2, X-Fact (Hindi), ISOT. Three more were rejected for licence or quality. [data_audit_findings.md]

**6. How did you split the data?**
Stratified random split by (language, source, label): train 26,711, validation 5,724, test 5,722. It is not split by website, which is why I added leave-one-source-out.

**7. What is wrong with your data?**
The source predicts the label: real texts are mostly headlines and fake texts are fact-checked claims. A rule that guesses from the source alone scores 0.811 macro-F1 without reading the text. I measured this, reduced obvious leaks (for example the final full stop), and reported the rest. [dataset_build_findings.md]

**8. Did you check the licences?**
Yes. Several are research-use only, so the project is for study and is not a product. The About page says so.

## Models and metrics
**9. Why macro-F1 and not accuracy?**
Macro-F1 averages the score on both classes, so a model cannot look good by guessing the bigger class. I also report ROC-AUC, confusion matrices and calibration.

**10. Why MuRIL?**
It was pre-trained on Indian languages (including Hindi and some transliterated text), while XLM-R is broader. They came out almost equal: 0.945 vs 0.943 macro-F1. With 3 seeds each, that difference is not meaningful.

**11. Why simple baselines first?**
To know what the heavy models add. The best classical model (character n-grams + SVM) scores 0.902 on our test split. MuRIL adds about 4 points on our own split but almost nothing on LIAR2 (0.58 vs 0.57).

**12. How did you train?**
Custom PyTorch loop, class-weighted cross-entropy, learning rate 2e-5 with warm-up and linear decay, batch 16, 3 epochs, bfloat16, 3 random seeds, best epoch chosen on validation macro-F1, fixed seed 42 for everything else.

**13. How do you know it is not overfitting?**
Validation chose the epoch and the test split was used once for reporting. But a random split cannot detect source-style learning, which is why the outside sources matter.

## The central finding
**14. Your test score is 0.945. Why do you say it is not good?**
That score is on held-out data from the *same* sources. On LIAR2 (a different source) macro-F1 is about 0.58. When I removed one training source entirely, accuracy on that source fell from 0.92 to 0.98 (when it was in training) to between 0.22 and 0.75 (when left out). The model learned part of each source's style.

**15. What is leave-one-source-out?**
Train without one source, test on that source. It measures generalisation to a source the model has never seen. For IFND it was right only 22% of the time. [loso_results.md]

**16. What is the ISOT experiment?**
In ISOT, the rule "the text contains Reuters means real" is right 99.3% of the time. Models trained on ISOT score 0.99 inside it but only 0.32 to 0.43 on our data. It shows how a high score can come from a shortcut. [isot_leakage.md]

**17. Did the cross-lingual test work?**
Partly. MuRIL trained on Hindi only scores 0.77 on English, and the reverse is also 0.77, so it transfers well above chance; XLM-R was weaker one way (0.61). Classical models stay about chance.

**18. How would you fix the data problem?**
Collect claims with both labels, on the same topics, in the same style, from many sources; train on a mix and test on websites held out entirely; add evidence retrieval.

## Confidence, explanations, retrieval
**19. What is calibration?**
Whether "90% sure" means right 90% of the time. On our own test split the error is small (ECE 0.026). On LIAR2 it is 0.257 and on ISOT 0.477: the model is confidently wrong on unfamiliar sources. [calibration.md]

**20. How does the "not sure" answer work, and how did you pick 99%?**
A verdict is given only when confidence is at least 0.99. I chose it after looking at LIAR2 results, so it is a reasoned choice, not a clean test. A threshold chosen on validation data would be 0.5 and never fire, because validation data is the same kind as training data.

**21. How do you explain a prediction?**
By occlusion: remove each word, see how the fake-probability moves. LIME gave similar faithfulness and is slower and random. For texts with a clearly dominant word, removing the top three words flips the answer 76% of the time versus about 10% for random words. Only 38.5% of texts have such a word, so in the other cases the page says nothing stands out. [explanation_eval.md]

**22. Does a highlighted word mean that word is fake?**
No. It means the *model's* answer moves when that word is removed.

**23. How does the similar-claims search work, and how good is it?**
Character n-gram TF-IDF over 48,076 fact-checked claims, same language only. I judged 71 pairs by hand (one rater: me): 16 of 16 were the same claim at 70% similarity or above, and 22 of 29 at 60% or above. It is a small sample. A match does not prove your text is false. [retrieval_eval.md]

## The website and safety
**24. What is the biggest security risk, and what did you do?**
The link feature: a server that fetches URLs can be made to fetch internal addresses (SSRF). I resolve and check the address myself, refuse private ranges including IPv6 forms, connect to the checked address, re-check every redirect, and cap size and time. I tested it with 81 tests and broke the protections on purpose to confirm the tests catch it. [stage7_findings.md]

**25. How do you stop script injection through user text?**
Text is inserted with `textContent` only, never as HTML, and a strict content security policy blocks inline scripts. I tested a `<script>` payload in the browser.

**26. Do you store what users enter?**
No. It is analysed in memory and not logged.

**27. Is it ready to put on the internet?**
No. The rate limit is per process and the whole thing is a demo. It would need a proper gateway, monitoring and a bigger evaluation first.

## Ethics and honesty
**28. What harm could it do?**
A "likely real" label can give false comfort; a "likely fake" label could be used to dismiss true reports. Hence the wording, the "not sure" answer, and the notice on every page.

**29. What would you not claim?**
That it detects truth, that it works on every source, or that its confidence is reliable on unfamiliar text.

**30. What did you not do?**
No hand-collected test set yet (planned, with about 100 items kept unseen); no evidence-based verification; the Hindi interface text has not been reviewed by a second person.

## Questions to prepare yourself
- Derive F1 from precision and recall.
- Explain attention and fine-tuning in two sentences each.
- Why bfloat16? (Lower memory and faster on the RTX 4070 with little accuracy loss.)
- Explain TF-IDF and why character n-grams suit Hindi (spelling variants, no reliable word splitting).
