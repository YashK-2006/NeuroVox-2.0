// Private report nodes live only in the authenticated component.
function motorViews(root) {
  const find = (id) => root.querySelector("#" + id);
  const report = find("motorReport"),
    historyPanel = find("motorHistory");
  const ns = "http://www.w3.org/2000/svg";
  const date = (iso) => new Date(iso).toLocaleString();
  function add(parent, tag, text, cls) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (cls) node.className = cls;
    parent.append(node);
    return node;
  }
  function shape(parent, tag, attrs) {
    const node = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attrs))
      node.setAttribute(key, value);
    parent.append(node);
    return node;
  }
  function card(parent, title) {
    const el = add(parent, "section", null, "motor-card");
    add(el, "h2", title);
    return el;
  }
  function table(parent, points) {
    const t = add(parent, "table"),
      head = add(t, "thead"),
      row = add(head, "tr");
    for (const text of ["Test time", "Score", "Prediction interval", "CUSUM"])
      add(row, "th", text);
    const body = add(t, "tbody");
    for (const p of [...points].reverse()) {
      const tr = add(body, "tr");
      for (const value of [
        date(p.date),
        p.motor_updrs,
        p.lower + " – " + p.upper,
        p.cusum_triggered ? "Triggered" : "—",
      ])
        add(tr, "td", value);
    }
  }
  function trend(parent, points) {
    const el = card(parent, "Motor-score trend");
    if (!points.length) return;
    if (points.length === 1) {
      const point = points[0];
      add(el, "p", "●  " + point.motor_updrs + " motor UPDRS points", "motor-number");
      add(el, "p", date(point.date) + " · Prediction interval " + point.lower + " – " + point.upper);
      add(el, "p", point.cusum_triggered ? "CUSUM triggered." : "One session recorded. A trend needs another session.");
      return;
    }
    const fig = shape(el, "svg", {
      viewBox: "0 0 400 140",
      role: "img",
      "aria-label":
        "Scores by test time. Shaded prediction interval, latest point circled, triangles show demo CUSUM signals. Values follow in the table.",
    });
    const times = points.map((p) => Date.parse(p.date)),
      start = times[0],
      end = times.at(-1);
    const x = (i) =>
      end === start ? 200 : 14 + (372 * (times[i] - start)) / (end - start);
    const hi = Math.max(...points.map((p) => p.upper)) + 2,
      lo = Math.min(...points.map((p) => p.lower)) - 2;
    const y = (v) => 126 - (110 * (v - lo)) / (hi - lo);
    const pts = (key) => points.map((p, i) => x(i) + "," + y(p[key]));
    shape(fig, "polygon", {
      points: pts("upper").concat(pts("lower").reverse()).join(" "),
      class: "interval-fill",
    });
    shape(fig, "polyline", {
      points: pts("motor_updrs").join(" "),
      fill: "none",
      class: "trend-line",
      pathLength: 1,
    });
    points.forEach((p, i) => {
      if (points.length === 1)
        shape(fig, "line", {
          x1: x(i),
          x2: x(i),
          y1: y(p.lower),
          y2: y(p.upper),
          class: "trend-line",
        });
      shape(fig, "circle", {
        cx: x(i),
        cy: y(p.motor_updrs),
        r: i === points.length - 1 ? 5 : 2.5,
        class: "latest-point",
      });
      if (p.cusum_triggered)
        shape(fig, "path", {
          d: "M" + x(i) + " " + (y(p.motor_updrs) - 14) + " l-4 7 h8 z",
          class: "latest-point",
        });
    });
    add(el, "p", date(points[0].date) + " → " + date(points.at(-1).date));
    const details = add(el, "details");
    add(details, "summary", "Session values and alerts");
    table(details, points);
  }
  function history(points, version) {
    historyPanel.replaceChildren();
    const recent = find("recentTake");
    recent.replaceChildren();
    const badge = version
      ? version.startsWith("stub")
        ? "Demo data"
        : "NeuroVoz UPDRS"
      : "";
    if (points.length) {
      const latest = points.at(-1);
      if (badge) add(recent, "span", badge, "demo-tag");
      add(recent,"p",latest.motor_updrs + " motor UPDRS points","motor-number");
      add(recent,"p",date(latest.date));
    } else add(recent,"p","Your latest motor-score result will appear here after a completed voice test.");
    if (!points.length) {
      add(historyPanel, "p", "No sessions yet. Run a voice test to start your trend.");
      return;
    }
    if (badge) add(historyPanel, "span", badge, "demo-tag");
    trend(historyPanel, points);
  }
  function show(r) {
    report.replaceChildren();
    const h = add(report, "h1", "Voice test results");
    h.id = "resultsTitle";
    h.tabIndex = -1;
    find("motorPrint").hidden = !r?.quality.passed;
    if (!r?.quality.passed) {
      add(
        report,
        "p",
        r?.quality.issues.join(" ") ||
          "Complete a voice test to see its results.",
      );
      return;
    }
    const stub = r.model_version.startsWith("stub");
    const scaleMax = r.scale_max || 132;
    add(report, "span", stub ? "Demo data" : "NeuroVoz UPDRS", "demo-tag");
    add(report, "span", "Quality check passed", "quality-tag");
    add(
      report,
      "p",
      (stub
        ? "Illustrative score and model explanations. "
        : "NeuroVoz sustained-/a/ MDS-UPDRS Part III & explainable symptom estimate. ") +
        "Test completed · " +
        date(r.timestamp),
    );
    const grid = add(report, "div", null, "motor-grid");
    const score = card(grid, "Estimated motor UPDRS");
    const gauge = shape(score, "svg", {
      viewBox: "0 0 200 112",
      role: "img",
      "aria-label": r.motor_updrs + " of " + scaleMax + " motor-score points",
    });
    for (const cls of ["gauge-track", "gauge-value"]) {
      const path = shape(gauge, "path", {
        d: "M16 94 A84 84 0 0 1 184 94",
        fill: "none",
        pathLength: String(scaleMax),
        class: cls,
      });
      if (cls === "gauge-value")
        path.style.strokeDasharray = r.motor_updrs + " " + scaleMax;
    }
    shape(gauge, "text", {
      x: 100,
      y: 88,
      "text-anchor": "middle",
    }).textContent = r.motor_updrs.toFixed(1);
    add(
      score,
      "p",
      "MDS-UPDRS Part III points · scale 0–" +
        scaleMax +
        (r.severity_label ? " · " + r.severity_label : ""),
    );
    const uncertainty = card(grid, "Prediction interval");
    add(
      uncertainty,
      "strong",
      r.interval.lower + " – " + r.interval.upper,
      "motor-number",
    );
    add(
      uncertainty,
      "p",
      Math.round(r.interval.coverage * 100) +
        "% nominal coverage" +
        (stub ? " · illustrative conformal interval" : " · empirical dev OOF interval"),
    );
    const bar = add(uncertainty, "div", null, "interval-track"),
      band = add(bar, "i");
    band.style.left = (r.interval.lower / scaleMax) * 100 + "%";
    band.style.width =
      ((r.interval.upper - r.interval.lower) / scaleMax) * 100 + "%";
    const change = card(grid, "28-day change");
    const delta = r.change_28d.value;
    add(
      change,
      "strong",
      r.change_28d.available
        ? (delta > 0 ? "↑ +" : delta < 0 ? "↓ " : "→ ") + delta + " points"
        : "Insufficient history",
    );
    add(change, "p", "Compared with a test about 28 days earlier.");
    const why = card(grid, "Acoustic UPDRS drivers");
    add(
      why,
      "p",
      stub
        ? "Illustrative TreeSHAP display · model points"
        : "Exact linear acoustic feature shifts · UPDRS points",
    );
    for (const f of r.top_features) {
      const label = add(why, "p");
      add(
        label,
        "strong",
        f.name + "  " + (f.shap > 0 ? "+" : "") + f.shap + (stub ? "" : " pts"),
      );
      const track = add(why, "div", null, "feature-track"),
        fill = add(track, "i");
      const size =
        (45 * Math.abs(f.shap)) /
        Math.max(1, ...r.top_features.map((a) => Math.abs(a.shap)));
      fill.style.left = (f.shap < 0 ? 50 - size : 50) + "%";
      fill.style.width = size + "%";
      add(why, "small", f.meaning);
    }
    if (Array.isArray(r.symptoms) && r.symptoms.length) {
      const symSection = card(
        report,
        "Explainable motor & bulbar symptoms (by UPDRS severity & acoustics)",
      );
      if (r.severity_label) {
        add(
          symSection,
          "p",
          "Predicted severity band: " +
            r.severity_label +
            ". Symptom likelihoods combine this sample's 81 sustained-/a/ acoustics with observed NeuroVoz dev clinical rates in this UPDRS tier.",
        );
      }
      const sgrid = add(symSection, "div", null, "symptom-grid");
      for (const s of r.symptoms) {
        const scard = add(sgrid, "article", null, "symptom-card");
        const head = add(scard, "div", null, "symptom-head");
        add(head, "strong", s.name);
        add(
          head,
          "span",
          Math.round(s.probability * 100) + "% · " + s.status,
          "badge",
        );
        add(
          scard,
          "p",
          s.domain +
            " · NeuroVoz UPDRS tier prevalence: " +
            s.tier_counts +
            " (" +
            Math.round(s.tier_prevalence * 100) +
            "%) · Dev CV AUROC " +
            Number(s.dev_cv_auroc).toFixed(2),
          "symptom-meta",
        );
        const track = add(scard, "div", null, "feature-track"),
          fill = add(track, "i");
        fill.style.left = "0%";
        fill.style.width =
          Math.max(2, Math.min(100, Math.round(s.probability * 100))) + "%";
        add(scard, "small", s.explanation);
      }
      if (r.limitation_note) {
        add(symSection, "p", r.limitation_note, "symptom-meta");
      }
    }
    trend(report, r.history);
    add(
      report,
      "p",
      "Research prototype. This score is an estimate and not a medical diagnosis. Consult a clinician.",
    );
  }
  find("motorPrint").onclick = () => {
    const w = window.open("", "_blank", "popup");
    if (!w) {
      find("printError").textContent =
        "Allow pop-ups to open the printable report.";
      return;
    }
    w.opener = null;
    w.document.title = "NeuroVox · voice test report";
    const source = getComputedStyle(root);
    for (const token of ["--font","--step-3","--space-2","--space-4","--accent","--text","--line","--band","--border-strong","--print-paper","--print-ink","--print-accent"]) {
      w.document.documentElement.style.setProperty(token,source.getPropertyValue(token));
    }
    const style = w.document.createElement("style");
    style.textContent = root.querySelector("#reportPrintCSS").textContent;
    w.document.head.append(style);
    const copy = report.cloneNode(true);
    copy.className = "motor";
    w.document.body.append(copy);
    copy.querySelectorAll("details").forEach((d) => (d.open = true));
    w.focus();
    w.print();
  };
  show(null);
  history([], "");
  return { show, history };
}
