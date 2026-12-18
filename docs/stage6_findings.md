# Stage 6 findings: predictor, explanations, similar fact-checked claims

Numbers: `reports/explanation_eval.md`, `reports/retrieval_eval.md`, `reports/retrieval_robustness.json`,
`reports/retrieval_coverage.json`, and the hand judgements in `reports/retrieval_judgements.json`.

## 1. The shared predictor (`fnd.predict`)

Every text goes through the same steps: clean like training, check the language on the cleaned text, cut to 150
words, ask the model, apply the Uncertain threshold.

- **App model:** MuRIL seed 44, the run with the highest validation macro-F1 (0.9477; chosen by the rule fixed in
  Stage 4). **Threshold tau = 0.99** (chosen after seeing LIAR2, so LIAR2 is not an unbiased test of it).
- With that single model and threshold: our test split is answered 91% of the time at 97.4% accuracy; LIAR2 is
  answered 56.6% of the time at 74.2%; **ISOT (long wire-style articles) is answered 88.5% of the time at 49.0%**.
  On text that looks very different from the training data the model is confident and no better than chance. The
  app has to say that in plain words.
- **No verdict** is given (verdict "unsupported" with a reason) for empty text, text with fewer than 3 words after
  cleaning, Hindi typed in English letters ("Hinglish"), and any other language. The model never saw these, so any
  answer would only look like a result.
- Language detection was checked on our data: all 3,259 sampled Hindi texts were recognised as Hindi, and 1 of
  4,741 English texts was called Hinglish (a post that does mix Hindi words). Detection runs on the cleaned
  text; running it on raw text let a link such as "http://example.com/x" turn English into "other" (a bug found
  by a test).
- The loaded weights reproduce the saved Stage 4 probabilities (maximum difference below 0.02, bfloat16 noise).
- Speed on a CPU (no GPU needed): model load 2.7 s, then 0.03 s per prediction.

## 2. Explanations: occlusion vs LIME

200 balanced test texts (50 per language and label), the app model. "Drop" = how far deleting the 3 words an
explanation calls most supportive lowers the model's log-odds towards its own answer; "flips" = how often that
deletion changes the answer. Compared with deleting 3 random words.

| method | drop explained / random | flips explained / random | seconds (GPU / CPU) | top-5 stability across seeds |
|---|---|---|---|---|
| occlusion (remove each word in turn) | 2.85 / 0.45 | 30.4% / 4.1% | 0.016 / 0.1 to 0.2 | 1.00 (deterministic) |
| LIME (300 samples) | 2.99 / 0.39 | 31.5% / 3.8% | 0.074 / 1.2 to 1.9 | 0.55 |

- **Both methods point at words the model really uses**: deleting them hurts the answer 6 to 8 times more than
  deleting random words. They are about equally faithful; occlusion is 4 to 10 times faster and gives the same
  answer every time, while LIME's top-5 words change between runs (55% overlap).
- **But only 38.5% of texts have a clear single-word driver** (some word moves the log-odds by at least 0.3).
  For those, deleting the top 3 words flips the answer in 76% (occlusion) and 81% (LIME) of cases, versus about 10%
  for random words. For the other 61% the model relies on many redundant cues, every word scores about 0, and any
  list of "top words" would be arbitrary. **The app shows the words only when a clear driver exists and otherwise
  says that no single word stands out.**
- The words are often not what a person would call evidence. For "Prohibitory orders in Mumbai extended till
  September 30" the model's push towards "fake" comes from "in" and "Mumbai", and "till" pushes towards real. The
  explanation shows what the model uses, which is mostly style and source habits, and says nothing about whether
  the claim is true. We say this next to every explanation in the app.
- Decision: **occlusion is the default**, LIME stays available as the standard method named in the plan.

## 3. Similar fact-checked claims (`fnd.retrieval`)

- **Index:** 48,076 fact-checked claims from the ClaimReview feed (43,173 English, 4,903 Hindi), cleaned and
  de-duplicated; ratings: 36,002 false-type, 1,236 true-type, 10,838 other (misleading, mixed, etc.). It stays out of
  git (data licence) and is rebuilt by `python -I -m fnd.retrieval build` in about 45 seconds.
- **Mechanical check:** a claim is still found as the top match when 20% of its words are deleted (99.6%) or 40%
  (96.8%); intact copies are found 100% of the time.
- **Do the matches mean the same claim?** I sampled 71 query/match pairs across similarity bands from posts and
  headlines in our test split and judged each one by hand (one rater, so a careful sample and not a benchmark):

| similarity | English: same claim | Hindi: same claim |
|---|---|---|
| 0.30 to 0.40 | 0 of 7 | 0 of 7 |
| 0.40 to 0.50 | 0 of 7 | 1 of 7 |
| 0.50 to 0.60 | 1 of 7 | 1 of 7 |
| 0.60 to 0.70 | 5 of 7 | 1 of 6 |
| 0.70 to 0.85 | 7 of 7 | 2 of 2 |
| 0.85 and above | 7 of 7 | no sample |

  At 0.70 and above, **16 of 16** judged matches were the same claim; at 0.60 and above, 22 of 29 (76%). Below 0.60
  almost all were wrong (3 of 42). My first default of 0.50 was therefore too low, and the app uses
  **0.60 as the minimum and labels matches "close" (0.70 and above) or "possible, check it yourself" (0.60 to 0.70)**.
- **Matches are rare.** The share of texts with a best match of at least 0.60 is 4.1% for Constraint English posts and
  about 0.5% for Constraint Hindi posts and for news headlines (0.7 and above: 2.1%, 0.2%, 0%). That is expected:
  news headlines are not rumours, and most posts were never fact-checked. The feature helps when someone pastes a
  rumour that has already been debunked, and says "no close match found" otherwise.
- **A match does not mean the user's text is false.** In my sample a real news report of an event matched a debunked
  rumour about the same event (4 "same event, different claim" cases, counted as wrong). The app wording is "a
  fact-checker reviewed a similar claim and rated it X", with the link, and never "this is false".
- **Limits:** one rater and a small sample; one feed only; about 75% of its ratings are false-type; the Hindi side
  has only 4,903 claims; a Hindi claim cannot be matched to an English fact-check (that needs a multilingual
  sentence-embedding model, which would be a 400 to 500 MB download and is left as an optional upgrade).

## 4. What this means for the app (Stage 7)

1. Show the verdict only with its confidence and the Uncertain band; say what the model actually does (judges the style of
   fact-checked claims vs headlines) and give the ISOT-type warning for long articles.
2. Refuse Hinglish, other languages, empty or very short text, with a reason.
3. Show the word explanation only when a clear driver exists; otherwise say so.
4. Show "similar fact-checked claims" with their rating, publisher and link, labelled close / possible, and say
   "no close match" when there is none. This part gives the user something they can verify, independently of the
   classifier's shortcuts.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -I -m fnd.retrieval build                 # about 45 s, writes models/retrieval/
.\.venv\Scripts\python.exe -I -m fnd.retrieval search "text to look up"
.\.venv\Scripts\python.exe -I -m fnd.explain                         # about 10 min on the GPU
.\.venv\Scripts\python.exe -I -m fnd.retrieval_eval sample           # redraws the 71 pairs; judgements are in reports/retrieval_judgements.json
.\.venv\Scripts\python.exe -I -m fnd.retrieval_eval report
```
