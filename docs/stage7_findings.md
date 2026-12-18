# Stage 7: the website

## What was built

A FastAPI server (`src/fnd/web/`) plus five plain HTML pages, one stylesheet and four small scripts. No build step, no external fonts or libraries, no paid services.

| File | Job |
|---|---|
| `app.py` | Routes, rate limits, security headers, loading of the model and search index at start-up |
| `analysis.py` | Turns one text into verdict, confidence, explanation, similar claims and warnings |
| `safe_fetch.py` | Downloads a linked page without letting visitors reach private networks |
| `results.py` | Reads the Results page numbers from the `reports/` files |
| `static/` | Pages, `css/site.css`, `js/` (`i18n.js`, `common.js`, `detector.js`, `results.js`) |

API: `GET /api/health`, `POST /api/analyze` (`{"text": ...}`), `POST /api/analyze-url` (`{"url": ...}`), `GET /api/results`. Errors always look like `{"error": {"code", "message"}}`.

## Safety decisions and why

**Links (the risky feature).** A server that fetches any address a visitor types can be told to fetch addresses only the server can reach (`localhost`, a router, the cloud metadata address `169.254.169.254`). The fetcher therefore:

- accepts only `http`/`https`, ports 80/443, no `user:password@`, no control characters, no names such as `localhost`, `*.local`, `*.internal`;
- resolves the name itself and refuses the whole request if **any** answer is private, loopback, link-local, reserved, multicast, carrier-grade NAT, or an IPv6 address wrapping one of these (IPv4-mapped, 6to4, Teredo, NAT64);
- connects to the address it checked, keeping the name for the `Host` header and the TLS certificate check (stops "DNS rebinding", where a hostile DNS server answers "public" to the check and "127.0.0.1" to the connection);
- follows at most 3 redirects, by hand, checking every hop again;
- stops at 2 MB, 8 s per request, 15 s in total; accepts only HTML or plain text; ignores proxy settings from the environment.

**Checked how:** 81 tests with a fake DNS and fake web server (no network); mutation checks (I broke three protections on purpose and confirmed the tests fail: "all addresses public" 28 tests fail, "connect to the name" 3 fail, "skip checking redirects" 1 fails); and a real-network run that fetched `https://example.com` through the pinned-address path and refused 10 internal or malformed addresses.

**Page safety.** Content-Security-Policy `default-src 'self'` with no `unsafe-inline`, so there are no inline scripts or styles (the tests check the HTML and the scripts). User text and server text are put on the page with `textContent` only. Tested in a real browser with `<script>` and `<img onerror>` text: shown literally, nothing injected, no alert.

**Abuse limits.** 60 text checks and 12 link checks per minute per visitor, 100 KB request cap, 5,000-character text cap. The rate limit is per process and per address, which is enough for a demo and **not** a substitute for a real gateway if the site is ever put on the open internet.

**Privacy.** No text, link or result is written to disk or the log (a test checks that nothing is printed). The language choice stays in the browser's own storage.

## What the page says and why

- The verdict labels are "Likely fake / Likely real / Not sure", never "fake news" or "true". A permanent box says the model judges how a text looks, not whether it is true.
- Highlighted words appear only when one word clearly moves the answer (Stage 6: 38.5% of texts); otherwise the page says no word stands out.
- Similar claims are shown only above 60% similarity, labelled "close" at 70% or above, with a note that a match does not prove the text is false.
- Warnings for very short texts (6 words or fewer), long texts (over 30 words) and cut texts.
- For a link, the page title is checked when it has at least 3 words (the model was trained on headlines), else the start of the article.
- The Results page shows the bad news next to the good: 0.94 on our own split and 0.58 on LIAR2, the leave-one-source-out table, the confidence table.

## Seen while testing (real model, tau = 0.99)

- "Drinking hot water every hour kills the coronavirus": likely fake (99.4%), no standout word, one possible match ("Drinking water mixed with salt kills the novel coronavirus", rated False, 64%).
- A Hindi forwarded-rumour sentence ("फर्जी वीडियो: मोदी ने की घोषणा, सभी को मिलेंगे 15 लाख रुपये, शेयर करें") was called **likely real at 99.5%**. This is a confident wrong answer, the same weakness measured in Stage 5. It is a good example to show faculty, with the explanation that the model reads style, not truth.

## Limits of this stage

- Server error messages for links are in English even when the page is in Hindi.
- The Hindi interface text was written by the project author (an AI assistant drafted it) and should be read by a fluent speaker before submission.
- The page was checked in one browser (the in-app Chromium) at desktop and phone width. It was not checked with a screen reader.
- The rate limit and the link fetcher are designed for a demo on one computer.
