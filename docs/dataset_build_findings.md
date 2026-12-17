# Stage 2 findings: cleaning, leak removal and splitting

Numbers come from `reports/dataset_summary.md` (the build) and `reports/train_audit.md`
(the same Stage 1 audit, run on the cleaned training split). Seed 42.

## What the build does (in this order)

1. **Select** usable rows: labelled only; ClaimReview limited to Hindi and English and without
   `politifact.com`; IFND only its real half.
2. **Clean** (`fnd.clean`): remove links, @handles, `#`, "RT", broken characters (U+FFFD), curly
   quotes; remove "Fact Check:", "Claim:", "Video:" prefixes, trailing site names such as "| BOOM",
   and the final full stop or danda (।).
3. **Filter**: 3 to 150 words; really Hindi (no Marathi/Nepali words) or really English (not
   Spanish, French, German, Indonesian, Tagalog), using `fnd.langid`.
4. **Remove test leaks**: drop any training text that also appears in LIAR2, X-Fact Hindi or ISOT.
5. **Remove duplicates**, and every text that carries both labels.
6. **Cap** at 6,000 texts per (language, source, label), so no dataset dominates.
7. **Split** 70/15/15, stratified by (language, source, label).

## Result

| | Hindi fake | Hindi real | English fake | English real |
|---|---|---|---|---|
| train | 4,326 | 6,568 | 7,342 | 8,475 |
| validation | 927 | 1,408 | 1,573 | 1,816 |
| test | 926 | 1,407 | 1,573 | 1,816 |

Evaluation-only sets (never trained on): LIAR2 15,616 (9,617 fake, 5,999 real); X-Fact Hindi 1,156
(all fake, so recall only); ISOT 38,314 (17,392 fake, 20,922 real).
The processed files are not committed (licences); their SHA-256 fingerprints are in the summary.

## Did the shortcuts shrink?

Style-only AUC (a model that sees only length, capitals and punctuation; 0.5 = no information):

| | before (raw) | after (cleaned, pooled) |
|---|---|---|
| Hindi | 0.964 (Constraint Hindi alone) | **0.763** |
| English | 0.859 to 0.862 (Constraint, IFND alone) | **0.630** |

Gone: links and handles (83.8% vs 1.8% in Hindi Constraint, now 0% vs 0.1%), broken characters,
"Fact Check" prefixes (37.9% of IFND fake, now 0.2%), and non-English or Marathi texts.

## Mistakes the checks caught on the way (kept here because the report should say so)

- My first language filter only tested the *script*, so Spanish and French fact-checks became
  "English fake" and Marathi became "Hindi fake". A model would have learned "not English = fake".
  Fixed with word-based checks (`fnd.langid`, 21 test cases).
- Fake Hindi texts ended with a full stop or danda 34% of the time, real headlines 9%. Fixed by removing it.

## What is still weak (say this in the report and viva)

1. **The source still gives the label away.** Guessing the label from the dataset alone is right
   89.7% of the time in Hindi and 77.4% in English. Real = news headlines; fake = claims that
   fact-checkers picked. Words the label depends on: real headlines use "बोले, जानिए, जानें, देखें,
   via, says"; fake claims use "है, यह, वीडियो, तस्वीर, video, photo". A model may learn
   "looks like a headline" instead of "is true". Only the Constraint datasets contain both labels
   from one source (45% fake in English, 27% in Hindi).
2. **The in-domain test set is optimistic.** It is a random split inside the same sources, so
   scores on it will be high. The honest numbers come from tests the model never saw the source
   of (Stage 5): LIAR2, X-Fact Hindi, ISOT, leave-one-source-out, and our own hand-collected set.
3. **Plan change.** Stage 1 said we would keep each website entirely inside one split. Real and fake
   come from disjoint websites, so a website-wise split would put all real texts of a site in
   training and none in testing for some classes. I used stratified random splits instead and moved
   the "unseen source" evaluation to Stage 5.
4. **Language checks are heuristics** (function-word lists); short or mixed texts can be misjudged.
5. **Class balance** is 40/60 (Hindi) and 46/54 (English); handled with class weights and macro-F1.
6. Hindi "real" has only narrow sources (4 news sites plus news-agency tweets); Hindi "fake" claims
   are mostly from fact-checkers for 2018 to 2025.
