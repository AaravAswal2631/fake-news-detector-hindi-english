# ISOT leakage experiment

Share of articles that mention Reuters: real 99.8%, fake 1.2%.

**One rule, no learning** ("mentions Reuters -> real"), tested on the ISOT test split: accuracy 0.993, macro-F1 0.993.

Word TF-IDF + Logistic Regression trained on ISOT only. `inside ISOT` = its own held-out test split; the last columns test the same model on other data.

| trained on ISOT as | inside ISOT F1 | our test split F1 | our test AUC | LIAR2 F1 | LIAR2 AUC |
|---|---|---|---|---|---|
| full articles | 0.991 | 0.321 | 0.551 | 0.428 | 0.607 |
| first 60 words | 0.993 | 0.353 | 0.558 | 0.416 | 0.562 |
| first 60 words, Reuters removed | 0.975 | 0.433 | 0.550 | 0.479 | 0.565 |
| full articles, Reuters removed | 0.987 | 0.338 | 0.542 | 0.462 | 0.604 |

## Words the ISOT models rely on most

| trained as | towards FAKE | towards REAL |
|---|---|---|
| full articles | via, read more, image, read, featured image, featured, t, this | reuters, said, washington reuters, said on, u, u s, reuters the, on tuesday |
| first 60 words | just, trump, this, t, obama, is, you, it s | reuters, washington reuters, said, washington, reuters the, said on, on, u |
| first 60 words, Reuters removed | just, trump, obama, gop, t, us, president trump, this | said, said on, u, u s, on, president donald, on wednesday, on tuesday |
| full articles, Reuters removed | via, read more, read, image, featured image, featured, this, t | said, said on, u, u s, on, on tuesday, on wednesday, on thursday |
