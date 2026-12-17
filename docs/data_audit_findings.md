# Stage 1 findings: what the data audit showed

Source of every number: `reports/data_audit.md` (made by `python -I -m fnd.audit`, seed 42).
Downloads and their SHA-256 fingerprints: `data/manifest.json`.

## What we audited

12 datasets in three roles: **train** (5), **test** (3) and **evidence** (4: rejected, kept
only to show why). For each we measured: size, duplicates, empty and corrupted text, the same
text carrying both labels, fact-checker vocabulary per label, links and handles per label,
how well *writing style alone* predicts the label, how well the *website alone* predicts it,
the words the label depends on most, and texts shared between datasets.

## Findings

**1. Published "fake news" labels are often fact-check *write-ups*, not fake news.**
Share of texts containing fact-checker words (viral, fake, दावा, फर्जी...):

| dataset | fake | real |
|---|---|---|
| LlamaLens Hindi articles | 98.6% | 45.6% |
| Zenodo Hindi articles | 95.5% | 39.7% |
| BSAkash Hindi fake headlines | 87.7% (71.4% start with "Fact Check") | 5.0% (real headlines) |
| IFND English fake headlines | 63.1% (37.9% start with "Fact Check") | 0.6% |
| BharatFakeNewsKosh (both labels) | 62.9% | 61.0% |

A model trained on these learns "does this sound like a fact-check?". BharatFakeNewsKosh has
fact-check text under *both* labels, so its labels cannot be interpreted. All four are rejected
for training; claims and headlines are used instead.

**2. Every dataset has a shortcut a model could use instead of reading the meaning.**
A model that sees only writing style (length, links, capitals, punctuation), scored by ROC-AUC
(0.5 = no information):

| dataset | style-only AUC | what gives it away |
|---|---|---|
| ISOT | 0.970 | "(Reuters)" and place names in real; "via", "read", "image" in fake; `subject` column separates the labels perfectly |
| Constraint Hindi | 0.964 | links in 83.8% of real vs 1.8% of fake; @ or # in 71.7% vs 18.6% |
| Zenodo / LlamaLens Hindi | 0.942 / 0.926 | fact-check vocabulary |
| IFND | 0.862 | "Fact Check" prefix; 27 sites predict the label with purity 0.985 |
| Constraint English | 0.859 | links in 69.4% of real vs 32.2% of fake |
| ClaimReview | 0.680 | mixed languages and sources |
| LIAR2 | 0.678 | modest, good for a test set |

**3. Corrupted characters (�) are correlated with the label.**
IFND (a Hugging Face copy) has � in 38.6% of real headlines and 22.1% of fake ones. In English
Constraint, � appears in 6.0% of fake posts and in 0% of real ones. A model could learn
"has �" as a signal.

**4. Test and training data overlap.**
4,762 ClaimReview texts also appear in LIAR2 (4,761 from `politifact.com`); 392 English
Constraint posts also appear in LIAR2; 365 ClaimReview texts appear in English Constraint.
Training on these would make test scores meaningless.

**5. Duplicates and label noise are common.**
Near-duplicate rows: IFND 8,274 of 56,714 (535 texts carry both labels), ISOT 5,868, BSAkash real
985 of 6,158, English Constraint 290. Empty texts (nothing left after removing links): ISOT 715
(630 of them are fake articles with no body text) and ClaimReview 936.

**6. Hindi real data is thin and narrow.**
Hindi real text comes from four news sites (BSAkash headlines) and from Constraint
"non-hostile" posts (mostly news-agency tweets). ClaimReview has only 6 Hindi true-rated claims.
X-Fact Hindi has no real class at all, so it can only test recall on fake claims.

**7. A label-mapping fix.** About 1,300 "Pants on Fire" ratings and some "Four Pinocchios"
ratings were first left unlabelled; they are now fake. Ratings such as "Partly False", "Half
True" and "Mixture" stay unlabelled on purpose.

## Decisions for Stage 2 (cleaning and splitting)

1. **Training pools** (before cleaning, unique texts):
   Hindi fake ≈ 4.7k (ClaimReview) + 1.6k (Constraint); Hindi real ≈ 5.2k (BSAkash) + 4.3k (Constraint).
   English fake ≈ 25.6k (ClaimReview without PolitiFact) + 5.1k (Constraint);
   English real ≈ 32.8k (IFND) + 5.6k (Constraint). Large sources will be capped.
2. **No test text in training.** Drop every training text that also occurs in LIAR2, X-Fact or
   ISOT, and drop `politifact.com` from ClaimReview altogether (related statements, not only exact copies).
3. **Cleaning:** remove links, @handles and the # sign; delete � and standardise quotes and
   dashes; remove "Fact Check:" / "Claim:" prefixes; drop empty and duplicate texts; drop texts
   that carry both labels; keep Marathi out of the Hindi data.
4. **Re-measure after cleaning.** Run this audit on the cleaned training set and report its
   style-only AUC and top words. If style alone still separates the classes strongly (my working
   threshold: AUC above 0.80), we reduce it (match lengths, sample by source) and report the rest honestly.
5. **Splits by source.** Where possible, keep each website entirely on one side of a split, so the
   model is not tested on the sites it trained on. This is harder for datasets with no site
   information (Constraint), which will use ordinary stratified splits and say so.

## Limits of this audit

- The style-only model uses ten simple features; a stronger test (a transformer) comes in Stage 4.
- Fact-checker word lists are ours and cover Hindi and English only.
- The ClaimReview feed changes daily; the fingerprint in `data/manifest.json` identifies the copy we used.
- Licences: several sources are research-only (Constraint, IFND, BharatFakeNewsKosh) or unstated
  (ClaimReview, ISOT). Raw data is therefore not committed; the download script rebuilds it.
