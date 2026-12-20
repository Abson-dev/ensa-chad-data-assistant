// Browser client. Text from the model and the data goes through textContent only: nothing it says runs as HTML.
(function () {
  const $ = (id) => document.getElementById(id);
  const EXAMPLES = [
    ["Trace a variable", "How was the sex of the household head merged across the rounds? Is any value wrong?"],
    ["Check the merge", "What does the independent Stata check say about the merge, domain by domain?"],
    ["Compare seasons", "How has poor or borderline food consumption changed, comparing October with October?"],
    ["Compare regions", "Quelles régions ont les taux les plus élevés de consommation pauvre ou limite en octobre 2025 ?"],
  ];
  // chats: the account's chat list from the server; current: the open chat {id, title, turns}; data: the tables'
  // build info from /api/status; views: the Vega view of each answer's chart, for its report.
  let chats = [], current = null, running = false, limits = {}, data = null;
  const views = new WeakMap();
  function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }

  // Small safe renderer: headings, lists, tables, bold and inline code, built as DOM nodes.
  function inline(parent, text) {
    text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).forEach((p) => {
      if (p.startsWith("**") && p.endsWith("**") && p.length > 4) parent.append(el("strong", "", p.slice(2, -2)));
      else if (p.startsWith("`") && p.endsWith("`") && p.length > 2) parent.append(el("code", "", p.slice(1, -1)));
      else if (p) parent.append(document.createTextNode(p));
    });
  }
  function markdown(container, text) {
    const lines = text.split(/\r?\n/);
    for (let i = 0; i < lines.length;) {
      const l = lines[i];
      if (!l.trim()) { i++; continue; }
      if (/^\|.*\|\s*$/.test(l) && /^\|[\s:|-]+\|\s*$/.test(lines[i + 1] || "")) {
        const cells = (s) => s.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
        const t = el("table", "md"), head = t.createTHead().insertRow();
        cells(l).forEach((c) => { const th = el("th"); inline(th, c); head.append(th); });
        const body = t.createTBody();
        for (i += 2; i < lines.length && /^\|.*\|\s*$/.test(lines[i]); i++) { const r = body.insertRow(); cells(lines[i]).forEach((c) => inline(r.insertCell(), c)); }
        container.append(t); continue;
      }
      const h = l.match(/^(#{1,4})\s+(.*)/);
      if (h) { const e = el("h4"); inline(e, h[2]); container.append(e); i++; continue; }
      if (/^\s*([-*]|\d+\.)\s+/.test(l)) {
        const list = el(/^\s*\d/.test(l) ? "ol" : "ul");
        for (; i < lines.length && /^\s*([-*]|\d+\.)\s+/.test(lines[i]); i++) { const li = el("li"); inline(li, lines[i].replace(/^\s*([-*]|\d+\.)\s+/, "")); list.append(li); }
        container.append(list); continue;
      }
      const p = el("p");
      inline(p, l);
      container.append(p); i++;
    }
  }

  function fmt(v) {
    if (v === null || v === undefined) return "–";
    if (typeof v === "number") return Number.isInteger(v) ? v.toLocaleString("en-US") : v.toFixed(1);
    if (typeof v === "boolean") return v ? "yes" : "no";
    return String(v);
  }
  function csvCell(v) {
    let s = v === null || v === undefined ? "" : String(v);
    if (/^[=+\-@\t\r]/.test(s) && typeof v !== "number") s = "'" + s; // a text cell cannot run as a spreadsheet formula
    return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }
  function download(name, text, type) {
    const a = el("a");
    a.href = URL.createObjectURL(new Blob(["﻿" + text], { type }));
    a.download = name;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  function table(pub) {
    const box = el("div", "result-table");
    const bar = el("div", "table-bar");
    const filter = el("input");
    filter.type = "search"; filter.placeholder = "Filter rows"; filter.setAttribute("aria-label", "Filter rows");
    const count = el("span", "muted");
    const csv = el("button", "small", "Download CSV");
    csv.type = "button";
    bar.append(filter, count, csv);
    const wrap = el("div", "table-wrap"), t = el("table", "data");
    const head = t.createTHead().insertRow(), body = t.createTBody();
    let shown = pub.rows.slice(), sortBy = null, up = true;
    pub.columns.forEach((c) => {
      const th = el("th");
      const b = el("button", "sort", c.replace(/_/g, " "));
      b.type = "button";
      b.onclick = () => { up = sortBy === c ? !up : true; sortBy = c; paint(); };
      th.append(b); head.append(th);
    });
    function paint() {
      const q = filter.value.trim().toLowerCase();
      shown = pub.rows.filter((r) => !q || pub.columns.some((c) => String(r[c] ?? "").toLowerCase().includes(q)));
      if (sortBy) shown.sort((a, b) => { const x = a[sortBy], y = b[sortBy]; if (x === y) return 0; if (x === null) return 1; if (y === null) return -1; return (x > y ? 1 : -1) * (up ? 1 : -1); });
      body.textContent = "";
      shown.forEach((r) => {
        const tr = body.insertRow();
        pub.columns.forEach((c) => { const td = tr.insertCell(); td.textContent = fmt(r[c]); td.title = fmt(r[c]); if (typeof r[c] === "number") td.className = "num"; });
      });
      count.textContent = `${shown.length} of ${pub.rows.length} rows`;
    }
    filter.oninput = paint;
    csv.onclick = () => download(`ENSA_${pub.result_id}.csv`, [pub.columns.join(",")].concat(shown.map((r) => pub.columns.map((c) => csvCell(r[c])).join(","))).join("\n"), "text/csv");
    paint();
    wrap.append(t); box.append(bar, wrap);
    return box;
  }

  function sources(entry) {
    const d = el("details", "sources");
    d.append(el("summary", "", `Sources and tool calls (${(entry.tool_calls || []).length})`));
    const ol = el("ol");
    (entry.tool_calls || []).forEach((c) => {
      const li = el("li");
      li.append(el("code", "", c.tool), document.createTextNode(" " + Object.entries(c.args || {}).map(([k, v]) => `${k}=${v}`).join(", ")));
      ol.append(li);
    });
    d.append(ol);
    return d;
  }

  // The server's check of the answer's figures against this question's tool results (ensa_agent/grounding.py).
  function grounding(entry) {
    const g = entry.grounding;
    if (!g || !g.checked) return [];
    // Small whole numbers and years are not checked: say how many, so "all found" does not overstate the check.
    // Nor is the unit of a figure found only in a column of unknown unit.
    const notChecked = [];
    if (g.skipped) notChecked.push(`${g.skipped} not checked: small whole numbers and years`);
    if (g.unit_unchecked) notChecked.push(`${g.unit_unchecked} with a unit not checked`);
    const skipped = notChecked.length ? ` (${notChecked.join("; ")}).` : ".";
    // Figures found only in the reference documents are not data figures: named apart, attributed to their document.
    const docs = g.from_documents || [];
    const fromDocs = () => {
      const p = el("p", "grounding documents", `From the reference documents, not the data: ${docs.join(", ")} (attributed to their document, not checked against the tables).`);
      p.title = "These figures are in the passages of the documents the assistant searched, not in the data tool results.";
      return p;
    };
    if (g.ok && !docs.length) return [el("p", "grounding ok", (g.checked === 1 ? "The figure of this answer was found in the tool results"
      : `All ${g.checked} figures of this answer were found in the tool results`) + skipped)];
    if (g.ok) return (g.checked > docs.length ? [el("p", "grounding ok", "The other figures of this answer were found in the data tool results" + skipped)] : []).concat([fromDocs()]);
    const out = [];
    if (g.direction_mismatch && g.direction_mismatch.length) {
      const p = el("p", "grounding warn direction", `The direction does not match the figures, check before use: ${g.direction_mismatch.map((s) => `“${s}”`).join(" ")}`);
      p.title = "The sentence says the value rose (or fell) but its first figure is higher (or lower) than its second, or equal.";
      out.push(p);
    }
    if (g.unit_mismatch && g.unit_mismatch.length) {
      const p = el("p", "grounding warn unit", `Wrong unit, check before use: ${g.unit_mismatch.join(", ")} (a percentage found only as a count in the tool results, or a count found only as a percentage).`);
      p.title = "The figure is in the tool results, but not in the unit the answer gives it.";
      out.push(p);
    }
    if (g.unverified && g.unverified.length) {
      const p = el("p", "grounding warn", `Not found in the tool results, check before use: ${g.unverified.join(", ")}.`);
      p.title = "The assistant must take every figure from its tools. These were not found there, at the precision written.";
      out.push(p);
    }
    if (g.from_question && g.from_question.length) {
      const p = el("p", "grounding warn question", `From the question or an earlier turn, not checked: ${g.from_question.join(", ")}.`);
      p.title = "These figures appear in what was asked or said before, not in this question's tool results.";
      out.push(p);
    }
    if (docs.length) out.push(fromDocs());
    return out;
  }

  // Where an answer or a published table comes from (ensa_agent/provenance.py): names, dates, hashes, versions.
  function day(stamp) { return stamp ? String(stamp).slice(0, 10) : "unknown"; }
  function span(rounds) { return rounds.length <= 3 ? rounds.join(", ") : `${rounds[0]} to ${rounds[rounds.length - 1]} (${rounds.length} rounds)`; }
  function provenance(p) {
    if (!p || (!p.data && !("documents" in p))) return null;
    const parts = [];
    if (p.tables && p.tables.length) parts.push("Tables: " + p.tables.map((t) => `${t.tool}(${Object.entries(t.args || {}).map(([k, v]) => `${k}=${v}`).join(", ")})`).join("; "));
    if (p.rounds && p.rounds.length) parts.push("Rounds: " + span(p.rounds));
    const d = p.data, a = p.assistant || {}, x = p.documents;
    if (d) parts.push(`Data: ${d.mode}, built ${day(d.built_at)} from the pipeline run of ${day(d.pipeline_run)}, Stata check ${day(d.stata_checked_at)}, fingerprint ${d.fingerprint}`);
    if ("documents" in p) parts.push(x ? `Documents: index built ${day(x.built_at)}, ${x.documents} documents, ${Number(x.passages).toLocaleString("en-US")} passages, manifest ${x.manifest_fingerprint}` : "Documents: no index on this computer");
    parts.push(`Assistant: ${a.version}, commit ${a.commit}`);
    if (p.model) parts.push(`Model: ${p.model}`);
    const e = el("p", "provenance", "Provenance. " + parts.join(". ") + ".");
    e.title = "Where these figures come from: the tool calls, the rounds, the build of the tables and the version of the assistant.";
    return e;
  }

  // The reference documents the answer cites (ensa_agent/tools.cited_documents), with a link to their source. Only
  // http(s) links are made: a link comes from the manifest, never from the model.
  function cited(entry) {
    const docs = entry.documents || [];
    if (!docs.length) return null;
    const box = el("div", "documents-cited");
    box.append(el("p", "documents-title", "Documents cited"));
    const ul = el("ul");
    docs.forEach((d) => {
      const li = el("li");
      const label = `${d.title}, ${d.organisation}, ${d.year}, p. ${(d.pages || []).join(", ")}`;
      if (/^https?:\/\//i.test(d.url || "")) {
        const a = el("a", "", label);
        a.href = d.url; a.target = "_blank"; a.rel = "noopener noreferrer";
        li.append(a);
      } else li.append(document.createTextNode(label));
      ul.append(li);
    });
    box.append(ul);
    return box;
  }

  // The caveats every tool stored with its result, sent by the server whatever the model wrote or published.
  function caveats(entry) {
    if (!entry.caveats || !entry.caveats.length) return null;
    const box = el("div", "caveats");
    box.append(el("p", "caveats-title", "Caveats from the data"));
    const ul = el("ul");
    entry.caveats.forEach((c) => ul.append(el("li", "", c)));
    box.append(ul);
    return box;
  }

  // An opinion on the answer: kept with the account on the server, to find weak answers and new eval questions.
  function feedbackBox(entry, index) {
    const box = el("div", "feedback");
    if (entry.feedback) { box.append(el("span", "muted", "Thank you: your opinion was saved.")); return box; }
    if (!current || !current.id) return box;
    box.append(el("span", "", "Was this answer useful?"));
    const comment = el("textarea");
    comment.rows = 2; comment.maxLength = limits.feedback_comment_chars || 1000; comment.hidden = true;
    comment.placeholder = "Optional: what is wrong or missing?";
    comment.setAttribute("aria-label", "Comment on the answer");
    const send = el("button", "small", "Send");
    send.type = "button"; send.hidden = true;
    let rating = null;
    const choose = (r, b) => {
      rating = r;
      box.querySelectorAll(".rate").forEach((x) => x.classList.toggle("on", x === b));
      comment.hidden = false; send.hidden = false; comment.focus();
    };
    [["up", "\u{1F44D} Yes"], ["down", "\u{1F44E} No"]].forEach(([r, label]) => {
      const b = el("button", "rate", label);
      b.type = "button"; b.setAttribute("aria-label", r === "up" ? "Useful" : "Not useful");
      b.onclick = () => choose(r, b);
      box.append(b);
    });
    send.onclick = async () => {
      send.disabled = true;
      const body = { chat_id: current.id, turn: index, rating, comment: comment.value.trim() };
      const res = await fetch("/api/feedback", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).catch(() => null);
      if (res && res.ok) { entry.feedback = rating; box.replaceWith(feedbackBox(entry, index)); }
      else { send.disabled = false; box.append(el("span", "error", " Not saved, try again.")); }
    };
    box.append(comment, send);
    return box;
  }

  // ---- The answer as one HTML file ------------------------------------------------------------------------------
  // Built here from the answer in memory, as a new document whose nodes are made with textContent (the same safe
  // renderer as on screen), then serialised: every text is escaped. No script; inline CSS; works offline.
  const REPORT_CSP = "default-src 'none'; style-src 'unsafe-inline'; img-src data:";
  const REPORT_CSS = `
body { max-width: 900px; margin: 2rem auto; padding: 0 1.2rem; color: #1F2933; font: 14px/1.5 "Segoe UI", Roboto, Arial, sans-serif; }
h1 { color: #1E3A2A; font-size: 1.4rem; margin: 0 0 .2rem; } h2 { color: #1E3A2A; font-size: 1.05rem; margin: 1.4rem 0 .4rem; border-bottom: 1px solid #E2E6EB; padding-bottom: .2rem; }
h3, h4 { color: #1E3A2A; font-size: .98rem; margin: .8rem 0 .3rem; }
.banner { background: #FFF7E0; color: #83610A; border: 1px solid #F1E3BD; padding: .5rem .8rem; font-weight: 700; border-radius: 6px; }
.meta, .muted, .provenance { color: #4A5563; font-size: .8rem; overflow-wrap: anywhere; }
.q { background: #F3F5F7; border-left: 3px solid #1E3A2A; padding: .5rem .8rem; white-space: pre-wrap; }
code { background: #E9F4EC; color: #1F5C34; padding: 0 .25rem; border-radius: 4px; }
table { border-collapse: collapse; margin: .4rem 0 .8rem; font-size: .82rem; font-variant-numeric: tabular-nums; }
th, td { border: 1px solid #E2E6EB; padding: .2rem .5rem; text-align: left; vertical-align: top; } th { background: #F3F5F7; } td.num { text-align: right; }
.chart svg { max-width: 100%; height: auto; }
.grounding { padding: .3rem .6rem; border-radius: 6px; font-size: .85rem; } .grounding.ok { background: #E9F4EC; color: #1F5C34; } .grounding.warn { background: #FFF7E0; color: #83610A; font-weight: 600; }
.caveats, .documents-cited { border-left: 3px solid #83610A; padding: .3rem .8rem; font-size: .85rem; } .documents-cited { border-color: #2D7A46; }
.caveats-title, .documents-title { font-weight: 650; margin: 0 0 .2rem; } .note { color: #4A5563; font-size: .85rem; }
a { color: #1F5C34; }
@media print { body { margin: 0; max-width: none; font-size: 10pt; } h2 { break-after: avoid; } tr, .chart, .grounding { break-inside: avoid; } a { color: inherit; } }`;

  // The chart of the answer, drawn by Vega as SVG, cleaned before it enters the report: no script, no event handler,
  // no link out. The report's Content-Security-Policy would block them anyway.
  function cleanSvg(markup) {
    const svg = new DOMParser().parseFromString(markup, "image/svg+xml").documentElement;
    if (!svg || svg.localName !== "svg" || svg.getElementsByTagName("parsererror").length) return null;
    svg.querySelectorAll("script, foreignObject, iframe, embed, object, image, use, a").forEach((n) => n.remove());
    [svg, ...svg.querySelectorAll("*")].forEach((n) => [...n.attributes].forEach((a) => {
      if (/^on/i.test(a.name) || /href$/i.test(a.name)) n.removeAttribute(a.name);
    }));
    return svg;
  }

  function staticTable(pub) {
    const t = el("table"), head = t.createTHead().insertRow(), body = t.createTBody();
    pub.columns.forEach((c) => head.append(el("th", "", c.replace(/_/g, " "))));
    pub.rows.forEach((r) => {
      const tr = body.insertRow();
      pub.columns.forEach((c) => { const td = tr.insertCell(); td.textContent = fmt(r[c]); if (typeof r[c] === "number") td.className = "num"; });
    });
    return t;
  }

  function isDemo(entry) {
    const d = entry.provenance && entry.provenance.data;
    return !!((d && d.mode === "demo") || (data && data.synthetic));
  }

  function reportHtml(entry, svgMarkup) {
    const doc = document.implementation.createHTMLDocument("ENSA data assistant: answer");
    doc.documentElement.lang = "en";
    const meta = (attrs) => { const m = doc.createElement("meta"); Object.entries(attrs).forEach(([k, v]) => m.setAttribute(k, v)); return m; };
    const style = doc.createElement("style");
    style.textContent = REPORT_CSS;
    doc.head.prepend(meta({ charset: "utf-8" }), meta({ "http-equiv": "Content-Security-Policy", content: REPORT_CSP }),
      meta({ name: "viewport", content: "width=device-width, initial-scale=1" }));
    doc.head.append(style);
    const b = doc.body;
    if (isDemo(entry)) b.append(el("p", "banner", "SYNTHETIC DEMO DATA: every value is invented."));
    b.append(el("h1", "", "ENSA data assistant: answer"));
    b.append(el("p", "meta", `Asked ${entry.at ? String(entry.at).replace("T", " ").slice(0, 16) + " UTC" : "unknown"}; saved ${new Date().toISOString().slice(0, 10)}. `
      + "Survey estimates from the harmonised ENSA rounds: preliminary, not official ENSA or SISAAP results. Regional estimates are shared under the data owners' agreement: keep them out of anything public."));
    b.append(el("h2", "", "Question"), el("p", "q", entry.question));
    if (entry.place) b.append(el("p", "muted", `Place selected: ${entry.place.name} (${entry.place.level})`));
    if (entry.example) b.append(el("p", "muted", "Example · written by the server from the tables, no model"));
    b.append(el("h2", "", "Answer"));
    const text = el("div", "answer-text");
    markdown(text, entry.text || "");
    b.append(text);
    const pub = entry.published;
    if (pub) {
      b.append(el("h2", "", pub.title || "Table"));
      const svg = svgMarkup ? cleanSvg(svgMarkup) : null;
      if (svg) { const f = el("div", "chart"); f.append(doc.importNode(svg, true)); b.append(f); }
      if (pub.note) b.append(el("p", "note", "Assistant's note: " + pub.note));
      if (pub.caveats && pub.caveats.length) { const ul = el("ul", "result-caveats"); pub.caveats.forEach((c) => ul.append(el("li", "", c))); b.append(ul); }
      b.append(staticTable(pub));
      const rp = provenance(pub.provenance);
      if (rp) b.append(rp);
    }
    b.append(el("h2", "", "Check of the figures"));
    const checks = grounding(entry);
    if (checks.length) b.append(...checks); else b.append(el("p", "muted", "No figure of this answer was checked."));
    const docs = cited(entry);
    if (docs) b.append(docs);
    const cav = caveats(entry);
    if (cav) b.append(cav);
    const prov = provenance(entry.provenance);
    if (prov) b.append(el("h2", "", "Provenance"), prov);
    b.append(el("h2", "", `Tool calls (${(entry.tool_calls || []).length})`));
    const ol = el("ol");
    (entry.tool_calls || []).forEach((c) => {
      const li = el("li");
      li.append(el("code", "", c.tool), document.createTextNode(" " + Object.entries(c.args || {}).map(([k, v]) => `${k}=${v}`).join(", ")));
      ol.append(li);
    });
    b.append(ol);
    return "<!doctype html>\n" + doc.documentElement.outerHTML;
  }

  async function downloadReport(entry, index) {
    const view = views.get(entry);
    const svg = view ? await view.toSVG().catch(() => null) : null;
    const day = String(entry.at || new Date().toISOString()).slice(0, 10);
    download(`ensa-answer-${day}-${index + 1}.html`, reportHtml(entry, svg), "text/html");
  }

  // Questions the reader may ask next, built by the server from the tool calls (ensa_agent/followups.py). A click
  // puts the question in the box and sends it.
  function followupBox(entry) {
    const qs = entry.followups || [];
    if (!qs.length) return null;
    const box = el("div", "followups");
    box.append(el("span", "followups-title", "Ask next"));
    qs.forEach((q) => {
      const b = el("button", "followup", q);
      b.type = "button";
      b.onclick = () => { if (!running) { $("question").value = q; $("ask").requestSubmit(); } };
      box.append(b);
    });
    return box;
  }

  function renderTurn(entry, index) {
    const turn = el("article", "turn");
    turn.append(el("div", "q", entry.question));
    if (entry.place) turn.append(el("p", "place-tag", `Place selected: ${entry.place.name} (${entry.place.level})`));
    if (entry.example) turn.append(el("p", "example-tag", "Example · written by the server from the tables, no model"));
    const a = el("div", "a");
    if (entry.error) a.append(el("p", "error", entry.error));
    else {
      const text = el("div", "answer-text");
      markdown(text, entry.text || "");
      a.append(text);
      const pub = entry.published;
      if (pub) {
        const r = el("div", "result");
        r.append(el("h3", "", pub.title));
        if (pub.chart) {
          const c = el("div", "chart");
          r.append(c);
          requestAnimationFrame(() => window.ensaChart.draw(c, pub).then((view) => { if (view) views.set(entry, view); })
            .catch(() => c.replaceWith(el("p", "error", "The chart could not be drawn; the table below has the figures."))));
        }
        // The note is the assistant's own words (its figures are checked when it publishes); the caveats below it
        // come from the tool that made the table.
        if (pub.note) r.append(el("p", "note", "Assistant's note: " + pub.note));
        if (pub.caveats && pub.caveats.length) {
          const ul = el("ul", "result-caveats");
          pub.caveats.forEach((c) => ul.append(el("li", "", c)));
          r.append(ul);
        }
        r.append(table(pub));
        const rp = provenance(pub.provenance);
        if (rp) r.append(rp);
        a.append(r);
      }
      a.append(...grounding(entry));
      const docs = cited(entry);
      if (docs) a.append(docs);
      const cav = caveats(entry);
      if (cav) a.append(cav);
      const prov = provenance(entry.provenance);
      if (prov) a.append(prov);
      const next = followupBox(entry);
      if (next) a.append(next);
      const actions = el("div", "answer-actions");
      const report = el("button", "small report", "Download the answer (HTML)");
      report.type = "button";
      report.title = "One HTML file with the question, the answer, the chart, the table, the check, the caveats, the provenance and the tool calls. Works offline.";
      report.onclick = () => downloadReport(entry, index);
      actions.append(report);
      a.append(actions);
      a.append(sources(entry));
      a.append(feedbackBox(entry, index));
    }
    turn.append(a);
    return turn;
  }

  function paintSidebar() {
    const ul = $("history");
    ul.textContent = "";
    chats.forEach((c) => {
      const li = el("li"), b = el("button", current && c.id === current.id ? "active" : "", c.title);
      b.type = "button";
      b.onclick = () => openChat(c.id);
      const del = el("button", "delete", "\u00D7");
      del.type = "button"; del.title = "Delete this chat"; del.setAttribute("aria-label", `Delete the chat ${c.title}`);
      del.onclick = () => deleteChat(c);
      li.append(b, del); ul.append(li);
    });
    const n = current ? current.turns.reduce((s, t) => s + (t.tool_calls || []).length, 0) : 0;
    $("tool-count").textContent = n;
    $("tool-note").textContent = n ? "In this chat" : "None in this chat";
  }
  function paintAll() {
    $("info").hidden = true;
    $("thread").hidden = false;
    const thread = $("thread");
    thread.textContent = "";
    $("welcome").hidden = !!(current && current.turns.length);
    if (current) current.turns.forEach((t, i) => thread.append(renderTurn(t, i)));
    paintSidebar();
    thread.lastElementChild && thread.lastElementChild.scrollIntoView({ block: "start" });
  }

  // The chats are kept with the account on the server; the browser keeps nothing.
  async function api(path, options) {
    const res = await fetch(path, options);
    if (res.status === 401) { boot(); throw new Error("Your session has ended: sign in again."); }
    const j = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(j.detail || `The server answered ${res.status}.`);
    return j;
  }
  async function loadChats() { chats = await api("/api/chats").catch(() => []); paintSidebar(); }
  async function openChat(id) {
    if (running) return;
    try { current = await api(`/api/chats/${encodeURIComponent(id)}`); } catch (e) { current = null; }
    paintAll();
  }
  async function deleteChat(c) {
    if (running || !window.confirm(`Delete the chat "${c.title}"?`)) return;
    await api(`/api/chats/${encodeURIComponent(c.id)}`, { method: "DELETE" }).catch(() => null);
    if (current && current.id === c.id) current = null;
    await loadChats();
    paintAll();
  }

  async function ask(question) {
    if (running) return;
    if (!current) current = { id: null, title: question.slice(0, 60), turns: [] };
    running = true;
    $("send").disabled = true;
    $("welcome").hidden = true; $("info").hidden = true; $("thread").hidden = false;
    const live = el("article", "turn");
    live.append(el("div", "q", question));
    const steps = el("ol", "steps");
    const wait = el("p", "working", "Working\u2026");
    live.append(wait, steps);
    $("thread").append(live);
    live.scrollIntoView({ block: "start" });
    const entry = { question, tool_calls: [] };
    let answered = false;
    // The place picked with "@": the server checks its code against the places it knows.
    const body = { question, chat_id: current.id };
    if (chosenPlace) { body.context = { place: chosenPlace.code }; entry.place = chosenPlace; }
    chosenPlace = null; paintChip(); closePlaces();
    try {
      // The server takes the history from its own copy of the chat.
      const res = await fetch("/api/chat/stream", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      if (res.status === 401) { boot(); throw new Error("Your session has ended: sign in again."); }
      if (!res.ok) { const j = await res.json().catch(() => ({})); throw new Error(j.detail || `The server answered ${res.status}.`); }
      const reader = res.body.getReader(), dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let cut;
        while ((cut = buf.indexOf("\n\n")) >= 0) {
          const line = buf.slice(0, cut); buf = buf.slice(cut + 2);
          if (!line.startsWith("data: ")) continue;
          const ev = JSON.parse(line.slice(6));
          if (ev.type === "tool") { steps.append(el("li", "", `${ev.tool} ${Object.values(ev.args || {}).join(" · ")}`)); $("tool-count").textContent = Number($("tool-count").textContent) + 1; }
          if (ev.type === "answer") { const { type, chat_id, ...turn } = ev; Object.assign(entry, turn); current.id = chat_id; answered = true; }
          if (ev.type === "error") { entry.error = ev.message; current.id = ev.chat_id; }
        }
      }
      if (!answered && !entry.error) entry.error = "The connection closed before an answer arrived.";
    } catch (e) {
      entry.error = e.message;
    }
    current.turns.push(entry);
    refreshUsage();
    running = false;
    $("send").disabled = false;
    live.remove();
    $("thread").append(renderTurn(entry, current.turns.length - 1));
    await loadChats();
    $("thread").lastElementChild.scrollIntoView({ block: "start" });
  }

  // ---- "@" in the question box: the places the tables know (/api/places), picked as a removable chip --------------
  let placeList = null, placeMatches = [], placeActive = 0, chosenPlace = null;
  const plain = (s) => String(s).normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
  // The "@text" just before the cursor, or null.
  function atToken() {
    const box = $("question"), upto = box.value.slice(0, box.selectionStart);
    const m = upto.match(/(?:^|\s)@([^@\n]{0,40})$/);
    return m ? { start: upto.length - m[1].length - 1, text: m[1] } : null;
  }
  async function knownPlaces() {
    if (!placeList) placeList = await api("/api/places").then((j) => j.places || []).catch(() => null);
    return placeList || [];
  }
  async function updatePlaces() {
    const tok = atToken();
    if (!tok) { closePlaces(); return; }
    const all = await knownPlaces(), q = plain(tok.text);
    const starts = all.filter((p) => plain(p.name).startsWith(q)), inside = all.filter((p) => !plain(p.name).startsWith(q) && plain(p.name).includes(q));
    placeMatches = starts.concat(inside).slice(0, 8);
    if (!placeMatches.length || !atToken()) { closePlaces(); return; }
    placeActive = Math.min(placeActive, placeMatches.length - 1);
    paintPlaces();
  }
  function paintPlaces() {
    const ul = $("place-list");
    ul.textContent = "";
    placeMatches.forEach((p, i) => {
      const li = el("li", i === placeActive ? "active" : "", p.name);
      li.id = `place-${i}`;
      li.setAttribute("role", "option"); li.setAttribute("aria-selected", String(i === placeActive));
      li.append(el("span", "place-level", p.level));
      li.onmousedown = (e) => { e.preventDefault(); pickPlace(p); };
      ul.append(li);
    });
    ul.hidden = false;
    $("question").setAttribute("aria-activedescendant", `place-${placeActive}`);
  }
  function closePlaces() {
    placeMatches = []; placeActive = 0;
    $("place-list").hidden = true;
    $("question").removeAttribute("aria-activedescendant");
  }
  // The "@text" becomes the place's name; the place is kept as a chip until the question is sent or the chip removed.
  function pickPlace(p) {
    const box = $("question"), tok = atToken();
    if (tok) {
      const end = box.selectionStart;
      box.value = box.value.slice(0, tok.start) + p.name + box.value.slice(end);
      box.setSelectionRange(tok.start + p.name.length, tok.start + p.name.length);
    }
    chosenPlace = p;
    paintChip(); closePlaces(); box.focus();
  }
  function paintChip() {
    const bar = $("place-chip");
    bar.textContent = "";
    bar.hidden = !chosenPlace;
    if (!chosenPlace) return;
    const chip = el("span", "chip", `${chosenPlace.name} (${chosenPlace.level})`);
    const x = el("button", "chip-remove", "\u00D7");
    x.type = "button"; x.setAttribute("aria-label", `Remove the place ${chosenPlace.name}`);
    x.onclick = () => { chosenPlace = null; paintChip(); $("question").focus(); };
    chip.append(x);
    bar.append(el("span", "muted", "Place: "), chip);
  }
  // Keys of the open list; true when the key was for it.
  function placeKey(e) {
    if ($("place-list").hidden || !placeMatches.length) return false;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      placeActive = (placeActive + (e.key === "ArrowDown" ? 1 : -1) + placeMatches.length) % placeMatches.length;
      paintPlaces();
    } else if (e.key === "Enter" || e.key === "Tab") pickPlace(placeMatches[placeActive]);
    else if (e.key === "Escape") closePlaces();
    else return false;
    e.preventDefault();
    return true;
  }

  function showUsage(u) {
    if (!u) return;
    const left = Math.max(0, u.per_day - u.today);
    $("usage").textContent = `Questions today: ${u.today} of ${u.per_day}` + (left ? "" : " · limit reached, the example still works");
  }
  function refreshUsage() { fetch("/api/status").then((r) => r.json()).then((s) => showUsage(s.usage)).catch(() => {}); }

  // The fixed example: a new chat holding one answer written by the server, at no cost.
  async function showExample() {
    if (running) return;
    running = true;
    try {
      const j = await api("/api/example", { method: "POST" });
      current = { id: j.chat_id, title: "Example", turns: [j.turn] };
      await loadChats();
    } catch (e) {
      current = { id: null, title: "Example", turns: [{ question: "Example", error: e.message, tool_calls: [] }] };
    }
    running = false;
    paintAll();
  }

  // "How it works" and "Rounds and data", filled from /api/about.
  async function showInfo(kind) {
    const body = $("info-body");
    body.textContent = "";
    $("welcome").hidden = true; $("thread").hidden = true; $("info").hidden = false;
    const about = await api("/api/about").catch(() => ({}));
    const data = about.data || {}, lim = about.limits || {}, cells = lim.small_cells || {};
    if (kind === "how") {
      body.append($("how-it-works").content.cloneNode(true));
      body.querySelectorAll("[data-fill]").forEach((n) => {
        const k = n.dataset.fill, v = [data[k], lim[k], cells[k]].find((x) => x !== undefined && x !== null);
        if (v !== undefined) n.textContent = String(v);
      });
      return;
    }
    body.append(el("h2", "", "Rounds and data"));
    body.append(el("p", "", data.built_at
      ? `${data.rounds} rounds, ${Number(data.households).toLocaleString("en-US")} households, ${data.indicators} indicators. Tables built ${day(data.built_at)} from the pipeline run of ${day(data.pipeline_run)}; Stata check of the merge ${day(data.stata_checked_at)}.`
      : "The agent's tables are not built: run python build_agent_data.py."));
    if (data.synthetic) body.append(el("p", "error", "SYNTHETIC DEMO DATA: every value is invented."));
    const agent = about.agent || {};
    body.append(el("p", "muted", `Assistant version ${agent.version || "unknown"}, commit ${agent.commit || "unknown"}. `
      + `Fingerprint of the tables: ${data.fingerprint || "unknown"}. Each answer and each published table shows these, with the rounds it covers.`));
    const rows = about.rounds || [];
    if (rows.length) {
      body.append(el("h3", "", "The rounds"));
      const names = { round_id: "Id", round: "Round", season: "Season", generation: "Questionnaire", households: "Households", weighted: "Weighted", fieldwork_start: "Fieldwork from", fieldwork_end: "to" };
      const cols = Object.keys(rows[0]);
      const t = el("table", "md"), head = t.createTHead().insertRow();
      cols.forEach((c) => head.append(el("th", "", names[c] || c)));
      const tb = t.createTBody();
      rows.forEach((r) => { const tr = tb.insertRow(); cols.forEach((c) => { tr.insertCell().textContent = fmt(r[c]); }); });
      const wrap = el("div", "table-wrap");
      wrap.append(t);
      body.append(wrap);
      body.append(el("p", "muted", "February rounds fall in the lean season, October rounds after the harvest: compare within a season. A new questionnaire generation can change how a variable was asked; the merge rules say how it was harmonised. Unweighted rounds have no usable sampling weight."));
    }
    if ((about.tables || []).length) {
      body.append(el("h3", "", "The tables the assistant reads"));
      const ul = el("ul");
      about.tables.forEach((t) => { const li = el("li"); li.append(el("code", "", t.name), document.createTextNode(" " + t.holds + ".")); ul.append(li); });
      body.append(ul);
    }
    body.append(el("h3", "", "The assistant's tools"));
    const ul = el("ul");
    (about.tools || []).forEach((t) => { const li = el("li"); li.append(el("code", "", t.name), document.createTextNode(" " + t.does)); ul.append(li); });
    body.append(ul);
  }

  function open(kind) {
    if (kind === "example") showExample(); else showInfo(kind);
  }

  function show(id) { ["lock", "change", "app"].forEach((x) => { $(x).hidden = x !== id; }); }

  // The password form: required while the password is temporary, optional from the side bar.
  function askNewPassword(required) {
    show("change");
    $("change-why").textContent = required ? "Your password is temporary: choose your own to continue." : "Change your password. Your other sessions will end.";
    $("change-cancel").hidden = required;
    $("pw-rule").textContent = `At least ${limits.password_min_chars || 10} characters, varied, without your email address.`;
    ["pw-current", "pw-new", "pw-again"].forEach((x) => { $(x).value = ""; });
    $("change-error").textContent = "";
    $("pw-current").focus();
  }

  function start(status) {
    show("app");
    limits = status.limits || limits;
    data = status.data || null;
    placeList = null; chosenPlace = null; paintChip();
    // Name and email on two lines: a long address is cut at the end of its own line, not the name.
    $("who").replaceChildren(el("span", "who-name", status.user.name), el("span", "who-email", status.user.email));
    const banner = $("banner");
    const notes = [];
    if (status.data && status.data.synthetic) notes.push("SYNTHETIC DEMO DATA: every value is invented.");
    if (!status.data) notes.push("The agent's tables are not built: run python build_agent_data.py.");
    if (!status.has_api_key) notes.push("No ANTHROPIC_API_KEY is set: the assistant cannot answer yet, but the example works without it.");
    banner.textContent = notes.join(" "); banner.hidden = !notes.length;
    if (status.data) $("kicker").textContent = `${status.data.rounds} rounds · ${Number(status.data.households).toLocaleString("en-US")} households · 2018 to 2025`;
    const box = $("examples");
    box.textContent = "";
    EXAMPLES.forEach(([title, q], i) => {
      const b = el("button", "example");
      b.type = "button";
      // The card shows the question it sends: a click asks it at once.
      const words = el("span", "example-words");
      words.append(el("span", "example-title", title), el("span", "example-q", q));
      b.append(el("span", "num", String(i + 1).padStart(2, "0")), words);
      b.onclick = () => { $("question").value = q; ask(q); $("question").value = ""; };
      box.append(b);
    });
    showUsage(status.usage);
    current = null;
    paintAll();
    loadChats();
  }

  document.querySelectorAll("[data-open]").forEach((b) => { b.onclick = () => open(b.dataset.open); });
  $("info-back").onclick = () => paintAll();
  $("ask").addEventListener("submit", (e) => { e.preventDefault(); const q = $("question").value.trim(); if (q) { $("question").value = ""; ask(q); } });
  $("question").addEventListener("keydown", (e) => {
    if (placeKey(e)) return;
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("ask").requestSubmit(); }
  });
  $("question").addEventListener("input", updatePlaces);
  $("question").addEventListener("blur", closePlaces);
  $("new-chat").onclick = () => { if (!running) { current = null; paintAll(); $("question").focus(); } };
  $("lock").addEventListener("submit", async (e) => {
    e.preventDefault();
    const res = await fetch("/api/login", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: $("email").value, password: $("password").value }) });
    $("password").value = "";
    if (res.ok) { $("lock-error").textContent = ""; boot(); }
    else { const j = await res.json().catch(() => ({})); $("lock-error").textContent = j.detail || "Could not sign in."; }
  });
  $("change").addEventListener("submit", async (e) => {
    e.preventDefault();
    if ($("pw-new").value !== $("pw-again").value) { $("change-error").textContent = "The two new passwords differ."; return; }
    const res = await fetch("/api/password", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ current: $("pw-current").value, new: $("pw-new").value }) });
    const j = await res.json().catch(() => ({}));
    if (res.ok) { ["pw-current", "pw-new", "pw-again"].forEach((x) => { $(x).value = ""; }); boot(); }
    else $("change-error").textContent = j.detail || "Could not change the password.";
  });
  $("change-open").onclick = () => askNewPassword(false);
  $("change-cancel").onclick = () => show("app");
  $("sign-out").onclick = async () => {
    await fetch("/api/logout", { method: "POST" }).catch(() => null);
    chats = []; current = null;
    $("thread").textContent = "";
    boot();
  };

  async function boot() {
    const status = await fetch("/api/status").then((r) => r.json()).catch(() => ({ locked: true }));
    if (status.locked) { show("lock"); $("email").focus(); }
    else if (status.user.must_change) askNewPassword(true);
    else start(status);
  }
  // Chats saved in the browser by earlier versions: they now live with the account on the server.
  try { localStorage.removeItem("ensa-agent-chats"); } catch (e) { /* nothing to remove */ }
  boot();
})();
