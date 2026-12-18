# Limitations, ethics and risks

Use this as the source for the report's section 8, slide 13 and viva questions 28 to 30. Each item says what is true, how we know, and what we did about it.

## Limitations of the model

| # | Limitation | Evidence | What we did |
|---|---|---|---|
| 1 | It recognises style, not truth | Source-only guess scores 0.811 macro-F1; MuRIL 0.945 on own split but about 0.58 on LIAR2 | Reported both numbers everywhere; wording on the site |
| 2 | Poor transfer to unseen sources | Leave-one-source-out accuracy 0.22 to 0.75 vs 0.92 to 0.98 when seen | Reported; flagged as the main finding |
| 3 | Overconfident on unfamiliar text | ECE 0.257 (LIAR2), 0.477 (ISOT); 21% and 43% sure-and-wrong | "Not sure" band at 0.99 |
| 4 | The 0.99 threshold was chosen after seeing LIAR2 | A validation-chosen threshold was 0.5 and never fired | Stated openly; it is a design choice, not a clean test |
| 5 | Confident mistakes still happen | A Hindi "15 lakh" forward was called real at 99.5% | Shown in the demo as the limitation |
| 6 | Only short text; no Hinglish | Language check refuses Hinglish and other languages | Clear message instead of a guess |
| 7 | Hindi and English only, same-language search only | Cross-lingual retrieval unsupported | Listed as future work |
| 8 | Word explanations often absent | Only 38.5% of texts have a clearly dominant word | Page says "no single word stands out" |
| 9 | Search covers few everyday posts | Matches at or above 0.60 for 4.1% of English Constraint posts and about 0.5% of Hindi posts and headlines | Said on the page: no match does not mean true or false |
| 10 | Small hand-judged retrieval sample, one rater | 71 pairs, rated by the author | Reported as a rough guide |
| 11 | No hand-collected test set yet | Planned for later | The report must say this; keep about 100 items unseen when it is built |

## Limitations of the data
- Random split, not split by website.
- Label meaning differs by source (hostility posts, fact-checker ratings, politician statements). "Fake" is not one thing.
- ClaimReview ratings are mapped to fake or real by a coarse rule; unclear ratings get no label and are left out of training.
- Several datasets are research-use only (see `src/fnd/data/sources.py`).
- ISOT is available only for outside testing because of the Reuters shortcut.

## Risks of use (ethics)
- **False comfort.** "Likely real" may be read as "true". Mitigation: wording, permanent disclaimer, "not sure" answers.
- **Dismissing true information.** "Likely fake" may be used to attack a true report. Mitigation: the verdict is called a resemblance, not a finding, and similar claims link to human fact-checks.
- **Bias.** Politician names and topics appear in the model's mistakes (error analysis); it may treat some topics or groups unfairly. Not measured further.
- **Automation of censorship.** The tool must not be used to remove content automatically.
- **Gaming.** Anyone can rewrite a rumour in headline style. The tool is not adversarially robust (not tested).

## Risks of the website
- **Server-side request forgery** through the link feature: mitigated and tested (see [stage7_findings.md](stage7_findings.md)).
- **Script injection:** text is never parsed as HTML; strict content security policy; tested.
- **Abuse and cost:** simple in-memory rate limit, size caps. Not enough for the open internet.
- **Privacy:** nothing stored or logged; the link feature does download third-party pages from the server.
- **Accessibility:** checked at two widths in one browser; not checked with a screen reader.
- **Hindi text quality:** drafted by the author and an AI assistant; needs review by a fluent reader.

## Reproducibility notes
- Seeds are fixed (42, with 43 and 44 for repeat runs); package versions are pinned; model revisions are pinned in `config.yaml`.
- The ClaimReview feed and some hosts are not versioned, so raw downloads are fingerprinted in `data/manifest.json`; the live feed may change later.
- Model weights (about 5.9 GB) and raw data are not in git. Rebuilding them needs the commands in the README; one fine-tuning run took about 13 minutes on the RTX 4070 laptop GPU (774 s for MuRIL, seed 42).

## What we would not claim
That the system detects truth, that it works on sources outside our data, or that its stated confidence is reliable there.
