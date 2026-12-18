/* Results page: reads /api/results and draws tables and bars with textContent only. */
(function () {
  "use strict";
  const FND = window.FND, el = FND.el, t = function (k, v) { return FND.t(k, v); };
  const $ = function (id) { return document.getElementById(id); };
  let data = null;

  const f3 = function (x) { return x === null || x === undefined ? "–" : x.toFixed(2); };

  function table(id, head, rows) {
    const tbl = $(id);
    tbl.textContent = "";
    tbl.appendChild(el("thead", null, [el("tr", null, head.map(function (h, i) { return el("th", { scope: "col", class: i ? "num" : "", text: h }); }))]));
    tbl.appendChild(el("tbody", null, rows.map(function (r) { return el("tr", null, r.map(function (c, i) { return el(i ? "td" : "th", { scope: i ? null : "row", class: i ? "num" : "", text: c }); })); })));
  }

  function show(id, on) { $(id).classList.toggle("hidden", !on); }

  function render() {
    if (!data) return;
    const d = data;
    show("sec-models", !!d.models);
    if (d.models) {
      table("t-models", [t("r.model"), t("r.test"), t("r.hi"), t("r.en"), t("r.liar2"), t("r.liar2auc"), t("r.isot"), t("r.xfact")],
        d.models.map(function (m) { return [t("m." + m.model) + (m.seeds > 1 ? " ×" + m.seeds : ""), f3(m.test_f1), f3(m.hindi_f1), f3(m.english_f1), f3(m.liar2_f1), f3(m.liar2_auc), f3(m.isot_f1), f3(m.xfact_recall)]; }));
      $("oracle").textContent = d.source_oracle_f1 != null ? t("r.oracle", { n: d.source_oracle_f1.toFixed(2) }) : "";
    }
    show("sec-loso", !!d.loso);
    if (d.loso) {
      const bars = $("b-loso"); bars.textContent = "";
      d.loso.forEach(function (r) {
        bars.appendChild(el("div", { class: "bar-row" }, [
          el("span", { text: r.source }),
          el("div", { class: "bar-track", role: "img", "aria-label": r.source + ": " + FND.pct(r.unseen_accuracy) + "%" }, [el("div", { class: "bar-fill" + (r.unseen_accuracy < 0.5 ? " low" : ""), style: "width:" + FND.pct(r.unseen_accuracy) + "%" })]),
          el("span", { text: FND.pct(r.unseen_accuracy) + "%" })]));
      });
      table("t-loso", [t("l.source"), t("l.rows"), t("l.seen"), t("l.unseen"), t("l.svm")],
        d.loso.map(function (r) { return [r.source, String(r.rows), f3(r.seen_accuracy), f3(r.unseen_accuracy), f3(r.classical_unseen_accuracy)]; }));
    }
    show("sec-cal", !!d.calibration);
    if (d.calibration) {
      table("t-cal", [t("c.data"), t("c.acc"), t("c.conf"), t("c.ece"), t("c.wrong")],
        d.calibration.map(function (r) { return [t("c." + r.data), f3(r.accuracy), f3(r.mean_confidence), f3(r.ece), FND.pct(r.confident_and_wrong) + "%"]; }));
    }
    show("sec-cross", !!d.crosslingual);
    if (d.crosslingual) {
      const groups = {};
      d.crosslingual.forEach(function (r) { const k = r.model + "|" + r.trained_on; (groups[k] = groups[k] || []).push(r); });
      const avg = function (a, k) { return a.reduce(function (s, r) { return s + r[k]; }, 0) / a.length; };
      table("t-cross", [t("r.model"), t("x.train"), t("x.testhi"), t("x.testen")],
        Object.keys(groups).sort().map(function (k) { const a = groups[k]; return [t("m." + a[0].model), t("x." + a[0].trained_on), f3(avg(a, "hindi_f1")), f3(avg(a, "english_f1"))]; }));
    }
    show("sec-isot", !!d.isot);
    if (d.isot) $("isot-text").textContent = t("isot.t", { n: FND.pct(d.isot.rule_accuracy, 1), a: f3(d.isot.inside_f1), b: f3(d.isot.our_test_f1), c: f3(d.isot.liar2_f1) });
    show("sec-expl", !!d.explanation);
    if (d.explanation) $("expl-text").textContent = t("expl.t", { s: FND.pct(d.explanation.share_clear_driver), f: FND.pct(d.explanation.flip_explained), r: FND.pct(d.explanation.flip_random) });
    show("sec-retr", !!d.retrieval);
    if (d.retrieval) {
      const a = d.retrieval["at_0.7"], b = d.retrieval["at_0.6"];
      $("retr-text").textContent = t("retr.t", { a1: a.same_claim, n1: a.judged, a2: b.same_claim, n2: b.judged });
    }
  }

  document.addEventListener("DOMContentLoaded", async function () {
    try {
      const response = await fetch("/api/results");
      if (!response.ok) throw new Error("bad status");
      data = await response.json();
      render();
    } catch (e) {
      $("res-error").textContent = t("r.fail");
    }
  });
  document.addEventListener("fnd-lang-change", render);
})();
