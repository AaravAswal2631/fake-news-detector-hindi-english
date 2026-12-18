/* Detector page. All user text and server text is put on the page with textContent only, so it is never read as HTML. */
(function () {
  "use strict";
  const FND = window.FND, el = FND.el, t = function (k, v) { return FND.t(k, v); };
  const $ = function (id) { return document.getElementById(id); };
  let mode = "text", lastResult = null, busy = false;

  const SYMBOLS = { fake: "✕", real: "✓", uncertain: "?", unsupported: "–" };

  function setMode(next) {
    mode = next;
    $("tab-text").setAttribute("aria-selected", String(next === "text"));
    $("tab-url").setAttribute("aria-selected", String(next === "url"));
    $("panel-text").classList.toggle("hidden", next !== "text");
    $("panel-url").classList.toggle("hidden", next !== "url");
    (next === "text" ? $("text") : $("url")).focus();
  }

  function renderExamples() {
    const box = $("examples");
    box.textContent = "";
    ["ex.1", "ex.2", "ex.3"].forEach(function (key) {
      const text = t(key);
      const chip = el("button", { type: "button", class: "chip", text: text });
      chip.addEventListener("click", function () { setMode("text"); $("text").value = text; updateCount(); $("text").focus(); });
      box.appendChild(chip);
    });
  }

  function updateCount() { $("count").textContent = t("count", { n: $("text").value.length }); }

  function setStatus(message, isError) {
    const s = $("status");
    s.textContent = message || "";
    s.classList.toggle("error", !!isError);
  }

  function safeLink(url) { return typeof url === "string" && /^https?:\/\//i.test(url) ? url : null; }

  function highlighted(text, spans) {
    const box = el("p", { class: "analysed" });
    let at = 0;
    (spans || []).slice().sort(function (a, b) { return a.start - b.start; }).forEach(function (h) {
      if (h.start < at || h.end > text.length) return;
      if (h.start > at) box.appendChild(document.createTextNode(text.slice(at, h.start)));
      const side = h.weight > 0 ? "fake" : "real";
      box.appendChild(el("mark", { class: "hl " + side, title: (h.weight > 0 ? t("x.fake") : t("x.real")) + " (" + (h.weight > 0 ? "+" : "") + h.weight.toFixed(1) + ")", text: text.slice(h.start, h.end) }));
      at = h.end;
    });
    if (at < text.length) box.appendChild(document.createTextNode(text.slice(at)));
    return box;
  }

  function meter(r) {
    const tauPct = r.tau * 100, low = (1 - r.tau) * 100;
    const m = el("div", { class: "meter", role: "img", "aria-label": t("meter") + ": " + FND.pct(r.p_fake, 1) + "%" }, [
      el("div", { class: "fill", style: "width:" + (r.p_fake * 100).toFixed(2) + "%" }),
      el("span", { class: "tau", style: "left:" + low.toFixed(2) + "%" }),
      el("span", { class: "tau", style: "left:" + tauPct.toFixed(2) + "%" })
    ]);
    return el("div", null, [
      el("p", { class: "muted small", text: t("meter") + ": " + FND.pct(r.p_fake, 1) + "%" }), m,
      el("div", { class: "meter-labels" }, [el("span", { text: t("meter.real") }), el("span", { text: t("meter.fake") })]),
      el("p", { class: "muted small", text: t("meter.tau", { t: (r.tau * 100).toFixed(0) }) })
    ]);
  }

  function similarList(items) {
    const panel = el("div", { class: "panel" }, [el("h3", { text: t("s.h") })]);
    if (!items.length) { panel.appendChild(el("p", { class: "muted", text: t("s.none") })); return panel; }
    const list = el("ul", { class: "similar" });
    items.forEach(function (m) {
      const kind = m.verdict === "false" ? "false" : m.verdict === "true" ? "true" : "other";
      const href = safeLink(m.url);
      const meta = [t("s.rating") + ": " + m.rating];
      if (m.publisher) meta.push(t("s.by", { p: m.publisher }));
      if (m.date) meta.push(String(m.date).slice(0, 10));
      meta.push(t("s.sim", { n: FND.pct(m.similarity) }));
      list.appendChild(el("li", null, [
        el("div", null, [el("span", { class: "badge " + (m.strength === "close" ? "close" : "possible"), text: t(m.strength === "close" ? "s.close" : "s.possible") }), el("span", { class: "badge " + kind, text: m.rating })]),
        el("p", { text: m.claim, style: "margin:.4rem 0" }),
        el("p", { class: "muted small", style: "margin:0", text: meta.join(" · ") }),
        href ? el("a", { href: href, target: "_blank", rel: "noopener noreferrer", text: t("s.read") }) : null
      ]));
    });
    panel.appendChild(list);
    panel.appendChild(el("p", { class: "muted small", style: "margin-top:.8rem", text: t("s.note") }));
    return panel;
  }

  function render(r) {
    const box = $("result");
    box.textContent = "";
    box.classList.remove("hidden");
    const verdict = r.verdict;
    const head = el("div", { class: "verdict " + verdict }, [
      el("div", { class: "symbol", "aria-hidden": "true", text: SYMBOLS[verdict] || "?" }),
      el("div", null, [
        el("h2", { text: t("v." + verdict) }),
        el("p", { text: verdict === "unsupported" ? t("n." + (r.note_code || "too_short")) : t("v." + verdict + ".d") }),
        verdict === "unsupported" ? null : el("p", { class: "small", text: t("conf", { p: FND.pct(r.confidence, 1) }) })
      ])
    ]);
    box.appendChild(head);
    if (r.source) box.appendChild(el("p", { class: "muted small", style: "margin:.6rem 0 0", text: t(r.source.analysed === "title" ? "src.title" : "src.text", { host: r.source.host }) }));
    if (verdict === "unsupported") return;

    box.appendChild(el("div", { class: "panel" }, [meter(r)]));
    if (r.warnings && r.warnings.length) {
      box.appendChild(el("ul", { class: "warnings" }, r.warnings.map(function (w) { return el("li", { text: t("w." + w) }); })));
    }
    const ex = r.explanation || {};
    const xp = el("div", { class: "panel" }, [el("h3", { text: t("x.h") })]);
    if (ex.available) {
      xp.appendChild(el("p", { class: "muted small", text: t("x.hl") }));
      xp.appendChild(el("div", { class: "legend" }, [el("span", null, [el("mark", { class: "hl fake", text: t("x.fake") })]), el("span", null, [el("mark", { class: "hl real", text: t("x.real") })])]));
    } else {
      xp.appendChild(el("p", { class: "muted", text: t("x.none") }));
    }
    xp.appendChild(el("h3", { text: t("x.text"), style: "margin-top:1rem;font-size:1rem" }));
    xp.appendChild(highlighted(r.cleaned_text, ex.available ? ex.highlights : []));
    box.appendChild(xp);
    box.appendChild(similarList(r.similar_claims || []));
  }

  async function submit(event) {
    event.preventDefault();
    if (busy) return;
    const value = (mode === "text" ? $("text").value : $("url").value).trim();
    if (!value) { setStatus(t(mode === "text" ? "empty" : "emptyUrl"), true); return; }
    busy = true; $("go").disabled = true; setStatus(t("busy"), false);
    lastResult = null; $("result").classList.add("hidden"); $("result").textContent = "";      // never leave an old answer next to a new error
    try {
      const response = await fetch(mode === "text" ? "/api/analyze" : "/api/analyze-url", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(mode === "text" ? { text: value } : { url: value })
      });
      let data = null;
      try { data = await response.json(); } catch (e) { /* not JSON */ }
      if (!response.ok) {
        const message = response.status === 429 ? t("tooMany") : (data && data.error && data.error.message) || t("net");
        setStatus(message, true); return;
      }
      lastResult = data; setStatus("", false); render(data);
      $("result").focus({ preventScroll: false });
    } catch (e) {
      setStatus(t("net"), true);
    } finally {
      busy = false; $("go").disabled = false;
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    $("tab-text").addEventListener("click", function () { setMode("text"); });
    $("tab-url").addEventListener("click", function () { setMode("url"); });
    $("form").addEventListener("submit", submit);
    $("text").addEventListener("input", updateCount);
    $("clear").addEventListener("click", function () { $("text").value = ""; $("url").value = ""; $("result").classList.add("hidden"); $("result").textContent = ""; lastResult = null; setStatus("", false); updateCount(); });
    renderExamples(); updateCount();
  });
  document.addEventListener("fnd-lang-change", function () {
    renderExamples(); updateCount();
    if (lastResult) render(lastResult);
  });
})();
