# 14-slide outline (about 12 minutes plus a live demo)

Rule for every slide: one message, at most about 30 words on the slide, the rest in your speaking notes. Use the project's own figures (`reports/calibration_reliability.png`, the Results page) rather than drawing new ones.

| # | Title | On the slide | Say aloud |
|---|---|---|---|
| 1 | Title | Project name, your name, guide, SRM IST, date | One sentence on what the tool does |
| 2 | Why this matters | Misinformation in Hindi is under-served; short forwards spread fastest | Keep it to the problem, no statistics you cannot source |
| 3 | Objectives and scope | 5 objectives; "short claims and headlines, Hindi + English" | Say what you chose not to do (long articles, truth checking) |
| 4 | Data | 5 training sources, 3 outside-test sources; 38,157 texts after cleaning | Why 3 sources were rejected (licence, quality) |
| 5 | The data problem we found | Source predicts label: oracle macro-F1 0.81 without reading the text | Real texts are headlines, fake texts are fact-checked claims |
| 6 | Models | Baselines, then MuRIL and XLM-R; 3 seeds | Why MuRIL (Indian-language pre-training); why simple baselines first |
| 7 | Result 1: looks great | 0.945 vs 0.902 (own test split), bar chart | Be clear this is the same-source test |
| 8 | Result 2: the reality check | LIAR2 0.58; leave-one-source-out: one source 0.22 | "The model learned how texts look." This is the key slide |
| 9 | More evidence | ISOT: "Reuters means real" scores 0.993; cross-lingual 0.77 | Shortcuts: a high score can mean a shortcut |
| 10 | Honest confidence | Reliability plot; ECE 0.026 vs 0.257 vs 0.477; "Not sure" at 99% | Why the threshold exists and that it was chosen after seeing LIAR2 |
| 11 | Explanations and similar claims | Highlighted words; fact-check matches; 76% vs 10% faithfulness; 16/16 at 70% | Show only when meaningful; a match is not proof |
| 12 | Live demo | The website (English, then Hindi) | Script below |
| 13 | Limitations and ethics | 4 bullets from `limitations_and_risks.md` | Say them before the examiner does |
| 14 | Conclusion and future work | 3 findings; 3 next steps; thanks | End on the honest result, then questions |

## Demo script (2 minutes, rehearse it)
1. Detector, English example "Drinking hot water every hour kills the coronavirus": likely fake, a similar fact-checked claim appears.
2. Click Hindi, run a Hindi example: same behaviour.
3. Paste a plain headline ("City council approves new budget for road repairs"): show "Not sure" or "Likely real" and explain why.
4. Show one confident wrong answer (the Hindi "15 lakh" forward): say "this is the limitation in action".
5. Link tab: paste a news URL; then paste `http://localhost` and show it is refused.
6. Results page: point at the LIAR2 gap.

Have a screenshot of each step in the slides in case the laptop or network fails. Start the server five minutes early (the model takes a few seconds to load).

## Design notes
Plain background, one accent colour, a large readable Devanagari font (Nirmala UI or Noto Sans Devanagari) wherever Hindi appears, no animations. Put numbers in the largest text on the slide.
