// SmartDoc demo frontend: one page, hash routes, plain JS.
const $ = (s, el = document) => el.querySelector(s);
const view = $("#view");
let META = null;

const REASONS = {
  low_confidence: "The model is not confident enough for this document type",
  out_of_scope: "It does not look like one of our document types",
  low_department_confidence: "The department is unclear",
  auto: "Confident on type and department",
};
const RULES = {
  table: "routing table (fixed for this type)",
  hr_rule: "HR keyword rule",
  keywords: "department keyword rules",
  model: "department model (TF-IDF + zero-shot)",
};

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => (x == null ? "-" : `${(x * 100).toFixed(1)}%`);
const role = () => localStorage.getItem("role") || "employee";
const statusPill = (s) => `<span class="pill st-${s.split(" ")[0]}">${esc(s)}</span>`;

function toast(msg, error = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast" + (error ? " error" : "");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.add("hidden"), 4000);
}

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

// ---------- shared pieces ----------

function bars(obj, { sort = true, highlightTop = false, fmt = (v) => v } = {}) {
  let entries = Object.entries(obj || {});
  if (!entries.length) return `<div class="muted small">No data yet.</div>`;
  if (sort) entries.sort((a, b) => b[1] - a[1]);
  const max = Math.max(...entries.map((e) => e[1]), 1e-9);
  return `<div class="bars">${entries.map(([k, v], i) => `
    <div class="bar-row ${highlightTop ? (i === 0 ? "top" : "rest") : ""}" title="${esc(k)}: ${esc(fmt(v))}">
      <span>${esc(k)}</span>
      <div class="track"><div class="bar" style="width:${(v / max) * 100}%;${v ? "" : "min-width:0"}"></div></div>
      <span class="val">${esc(fmt(v))}</span>
    </div>`).join("")}</div>`;
}

function resultCard(r, doc = null) {
  const auto = !r.needs_review;
  const prefix = doc && doc.status === "Done" ? "Model's decision: " : "";
  const dec = auto
    ? `<div class="decision auto"><span class="icon">&#10003;</span><div>${prefix}Routed automatically to <b>${esc(r.department)}</b></div></div>`
    : `<div class="decision review"><span class="icon">!</span><div>${prefix}<b>Needs review</b> &middot; ${esc(REASONS[r.review_reason] || r.review_reason)}.
       Not sent to any department until a person checks it.</div></div>`;
  const oos = r.out_of_scope;
  const guess = oos ? ' style="color:var(--ink-2)"' : "";
  const th = r.type_threshold;
  const services = Object.entries(r.services || {}).map(([name, s]) => `
    <div class="service ${s.status === "ok" ? "ok" : ""} ${name === "summary" ? "wide" : ""}"><b>${esc(name)}</b>
      ${s.status === "ok" ? serviceValue(name, s.value)
        : s.status === "error" ? "error: " + esc(s.error) : "not connected yet"}</div>`).join("");
  const final = doc && doc.status === "Done" ? `<div class="decision" style="background:var(--accent-soft);color:var(--accent)"><span class="icon">&#10003;</span>
    <div>Reviewed: ${doc.doc_type === META.out_of_scope ? "<b>out of scope</b>, not routed to any department"
      : `<b>${esc(doc.doc_type)}</b> &rarr; <b>${esc(doc.department)}</b>`}${doc.corrected ? " (corrected by the reviewer)" : " (the model's answer confirmed)"}</div></div>` : "";
  return `
    ${final}${dec}
    <div class="grid grid-3">
      <div class="card">
        <h3>${oos ? "Closest type (not trusted)" : "Document type"}</h3>
        <div class="big"${guess}>${esc(r.doc_type)}</div>
        <div class="meter" title="confidence ${pct(r.type_confidence)}, threshold ${pct(th)}">
          <div class="fill" style="width:${r.type_confidence * 100}%;${oos ? "background:#b8b8b8" : ""}"></div>
          ${th != null && th <= 1 ? `<div class="mark" style="left:${th * 100}%"></div>` : ""}
        </div>
        <div class="meter-legend"><span>confidence ${(r.type_confidence * 100).toFixed(2)}%</span><span>auto from ${th > 1 ? "never" : (th * 100).toFixed(2) + "%"}</span></div>
        ${oos ? `<div class="muted small" style="margin-top:6px">The classifier always picks one of the six types, even for a recipe. The out-of-scope check says this text is none of them.</div>` : ""}
      </div>
      <div class="card">
        <h3>${auto ? "Department" : "Proposed department (not sent yet)"}</h3>
        <div class="big"${guess}>${esc(r.department)}</div>
        <div class="muted small">decided by the ${esc(RULES[r.department_rule] || r.department_rule)}${
          r.department_rule === "model" ? `, confidence ${pct(r.department_confidence)}` : ""}</div>
      </div>
      <div class="card">
        <h3>In scope?</h3>
        <div class="big">${r.out_of_scope ? '<span class="pill pill-bad">Out of scope</span>' : '<span class="pill pill-ok">In scope</span>'}</div>
        <div class="muted small">out-of-scope score ${r.out_of_scope_score.toFixed(3)} &middot; ${r.words} words, ${r.pieces} piece(s) &middot; ${r.seconds}s</div>${extractionLine(r.extraction)}
      </div>
    </div>
    <div class="grid grid-2">
      <div class="card"><h3>Type probabilities</h3>${bars(r.type_probabilities, { highlightTop: true, fmt: pct })}</div>
      <div class="card"><h3>Department probabilities</h3>${
        r.department_probabilities ? bars(r.department_probabilities, { highlightTop: true, fmt: pct })
        : `<div class="muted small">Not needed: ${esc(r.doc_type)} always goes to ${esc(r.department)} (routing table).</div>`}</div>
    </div>
    <div class="card"><h3>Other AI services</h3><div class="services">${services}</div></div>`;
}

const EXTRACTION = { digital_txt: "text file", digital_docx: "Word file", digital_pdf: "PDF text layer",
  pdf_ocr: "OCR (scanned PDF)", hybrid_pdf_ocr: "PDF text + OCR on scanned pages", image_ocr: "OCR (image)",
  digital_text: "text file", pasted_text: "pasted text" };
function extractionLine(x) {
  if (!x) return "";
  const label = EXTRACTION[x.method] || x.method;
  if (!x.ocr_used) return `<div class="muted small">read from: ${esc(label)}</div>`;
  const q = x.ocr_quality_score, warn = q < 0.7;
  return `<div class="small" style="margin-top:4px">read with ${esc(label)}, ${x.pages} page(s) &middot; OCR quality
    <strong class="${warn ? "ocr-low" : ""}">${pct(q)}</strong>${warn ? " (low: the text may have reading errors)" : ""}</div>`;
}

const SENTIMENT = { negative: "pill-bad", positive: "pill-ok", neutral: "pill-wait" };
function serviceValue(name, v) {
  if (name === "sentiment") return `<span class="pill ${SENTIMENT[v] || "pill-wait"}">${esc(v)}</span>`;
  if (name === "duplicates") return !v.length ? "no near-duplicate in the reference set"
    : v.map((d) => `<div class="dup">${esc(d.doc_id)} &middot; ${esc(d.label)} &middot; similarity ${pct(d.score)}<div class="muted">${esc(d.snippet)}</div></div>`).join("");
  return `<div class="service-text">${esc(typeof v === "object" ? JSON.stringify(v) : v)}</div>`;
}

async function pageSearch() {
  view.innerHTML = `
    <div class="page-head"><div><h1>Search</h1>
      <div class="muted">Search the document archive by meaning and keywords (BM25 + word2vec, from the AI services).</div></div></div>
    <div class="card"><div class="actions" style="margin:0">
      <input id="q" type="text" placeholder="customer complaint about delayed delivery" style="flex:1">
      <button id="go" class="primary">Search</button></div></div>
    <div id="hits"></div>`;
  const go = async () => {
    const q = $("#q").value.trim(); if (!q) return;
    $("#hits").innerHTML = `<div class="card muted"><span class="spinner"></span> searching...</div>`;
    try {
      const r = await api(`/api/search?q=${encodeURIComponent(q)}&k=10`);
      $("#hits").innerHTML = !r.results.length ? `<div class="card empty">No match.</div>`
        : `<div class="muted small" style="margin:8px 2px">Top ${r.results.length} of ${r.archive_size.toLocaleString()} archive documents</div>`
          + r.results.map((h) => `<div class="card hit"><div><b>${esc(h.label)}</b> <span class="muted small">#${esc(h.doc_id)} &middot; score ${h.score.toFixed(2)}</span></div>
             <div class="small">${esc(h.snippet)}...</div></div>`).join("");
    } catch (e) { $("#hits").innerHTML = `<div class="card empty">${esc(e.message)}</div>`; }
  };
  $("#go").onclick = go; $("#q").onkeydown = (e) => { if (e.key === "Enter") go(); };
  $("#q").focus();
}

// ---------- pages ----------

async function pageUpload() {
  view.innerHTML = `
    <div class="page-head"><div><h1>Upload a document</h1>
      <div class="muted">PDF, Word, plain text, or a scanned page / photo (OCR). The system finds its type and department, and decides whether a person should check it.</div></div>
      ${role() === "admin" ? `<button id="demo">Load 24 demo documents</button>` : ""}</div>
    <div class="card">
      <div id="drop" class="drop"><strong>Drop a file here</strong> or click to choose<div class="muted small">.pdf .docx .txt .eml, or a scan / photo (.png .jpg .tif): read with OCR</div></div>
      <input id="file" type="file" class="hidden" accept=".pdf,.docx,.txt,.md,.eml,.csv,.html,.png,.jpg,.jpeg,.tif,.tiff,.bmp,.webp">
      <div class="or">or paste the text</div>
      <textarea id="text" placeholder="Dear Sir, I was charged twice for my subscription..."></textarea>
      <div class="actions"><button id="go" class="primary">Analyze</button><span id="busy" class="muted hidden"><span class="spinner"></span> analyzing...</span></div>
    </div>
    <div id="result"></div>`;
  const drop = $("#drop"), file = $("#file");
  drop.onclick = () => file.click();
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); send(e.dataTransfer.files[0]); };
  file.onchange = () => send(file.files[0]);
  $("#go").onclick = () => send(null);
  if ($("#demo")) $("#demo").onclick = async () => {
    $("#demo").disabled = true; $("#demo").textContent = "Loading...";
    try { const r = await api("/api/demo/load", { method: "POST", body: new FormData() }); toast(r.message || `${r.added} demo documents added`); location.hash = "#documents"; }
    catch (e) { toast(e.message, true); $("#demo").disabled = false; $("#demo").textContent = "Load 24 demo documents"; }
  };

  async function send(f) {
    const fd = new FormData();
    if (f) fd.append("file", f); else fd.append("text", $("#text").value);
    fd.append("user", role());
    $("#busy").classList.remove("hidden"); $("#go").disabled = true;
    try {
      const d = await api("/api/documents", { method: "POST", body: fd });
      $("#result").innerHTML = `<div class="page-head"><h2>Result${d.filename ? " &middot; " + esc(d.filename) : ""}</h2><a href="#doc/${d.id}">Open document &rarr;</a></div>${resultCard(d.result)}`;
      refreshBadge();
    } catch (e) { toast(e.message, true); }
    finally { $("#busy").classList.add("hidden"); $("#go").disabled = false; }
  }
}

async function pageDocuments(queueOnly = false) {
  const opts = (arr) => arr.map((x) => `<option>${esc(x)}</option>`).join("");
  view.innerHTML = `
    <div class="page-head"><div><h1>${queueOnly ? "Review queue" : "Documents"}</h1>
      <div class="muted">${queueOnly ? "Documents the system did not route on its own, least confident first." : "Every document and where it went."}</div></div></div>
    <div class="card">
      ${queueOnly ? "" : `<div class="filters">
        <input id="q" type="text" placeholder="Search text or file name">
        <select id="f-status"><option value="">All statuses</option>${opts(["Routed", "Needs review", "Done"])}</select>
        <select id="f-type"><option value="">All types</option>${opts([...META.types, META.out_of_scope])}</select>
        <select id="f-dept"><option value="">All departments</option>${opts(META.departments)}</select></div>`}
      <div id="list"></div>
    </div>`;
  const load = async () => {
    const p = new URLSearchParams(queueOnly ? { status: "Needs review" } : {
      q: $("#q").value, status: $("#f-status").value, doc_type: $("#f-type").value, department: $("#f-dept").value });
    let rows = await api("/api/documents?" + p);
    if (queueOnly) rows.sort((a, b) => a.result.type_confidence - b.result.type_confidence);
    $("#list").innerHTML = rows.length ? `<table><thead><tr><th>#</th><th>Document</th><th>Type</th><th>Department</th><th>Confidence</th><th>Status</th>${queueOnly ? "<th>Why</th>" : ""}</tr></thead><tbody>
      ${rows.map((d) => `<tr data-id="${d.id}"><td>${d.id}</td>
        <td><div>${esc(d.filename || "pasted text")}</div><div class="preview">${esc(d.preview)}</div></td>
        <td>${esc(d.doc_type)}${d.corrected ? ' <span class="small muted">(corrected)</span>' : ""}${
          d.result.out_of_scope && d.status !== "Done" ? ' <span class="pill pill-bad">out of scope?</span>' : ""}</td>
        <td>${d.status === "Needs review" ? `<span class="muted">${esc(d.department)} (proposed)</span>` : esc(d.department)}</td><td>${pct(d.result.type_confidence)}</td><td>${statusPill(d.status)}</td>
        ${queueOnly ? `<td class="small">${esc(REASONS[d.result.review_reason])}</td>` : ""}</tr>`).join("")}</tbody></table>`
      : `<div class="empty">${queueOnly ? "Nothing to review." : "No documents yet. Upload one, or load the demo documents (Admin)."}</div>`;
    $("#list").querySelectorAll("tbody tr").forEach((tr) => (tr.onclick = () => (location.hash = "#doc/" + tr.dataset.id)));
  };
  if (!queueOnly) ["#q", "#f-status", "#f-type", "#f-dept"].forEach((s) => ($(s).oninput = load));
  load();
}

async function pageDoc(id) {
  const d = await api("/api/documents/" + id);
  const canReview = role() !== "employee" && d.status === "Needs review";
  const oos = d.result.out_of_scope;
  const opts = (arr, sel) => arr.map((x) => `<option ${x === sel ? "selected" : ""}>${esc(x)}</option>`).join("");
  view.innerHTML = `
    <div class="page-head"><div><a href="#documents">&larr; Documents</a><h1>${esc(d.filename || "Pasted text")} ${statusPill(d.status)}</h1>
      <div class="muted small">#${d.id} &middot; uploaded ${esc(d.created_at.replace("T", " "))} by ${esc(d.uploaded_by)}
      ${d.status === "Done" ? ` &middot; final: <b>${esc(d.doc_type)} / ${esc(d.department)}</b>` : ""}</div></div>
      ${role() === "admin" ? `<button id="del">Delete</button>` : ""}</div>
    ${canReview ? `<div class="card"><h2>Review</h2>
      <div class="actions">${oos
        ? `<button id="accept" class="good">Confirm: out of scope (not routed)</button><span class="muted">or it is one of ours:</span>`
        : `<button id="accept" class="good">Accept: ${esc(d.result.doc_type)} &rarr; ${esc(d.result.department)}</button><span class="muted">or correct:</span>`}
      <select id="r-type">${opts([...META.types, META.out_of_scope], d.result.doc_type)}</select>
      <select id="r-dept">${opts(META.departments, d.result.department)}</select>
      <button id="correct" class="primary">Save correction</button></div>
      ${oos ? `<div class="muted small" style="margin-top:8px">The out-of-scope check flagged this text. If it really is a document we handle, pick its type and department.</div>` : ""}</div>` : ""}
    ${resultCard(d.result, d)}
    <div class="grid grid-2">
      <div class="card"><h3>Extracted text</h3><div class="doc-text">${esc(d.text)}</div></div>
      <div class="card"><h3>Status history</h3><ul class="timeline">${d.history.map((h) => `
        <li><b>${esc(h.status)}</b> <span class="muted small">${esc(h.at.replace("T", " "))} &middot; ${esc(h.by)}</span><div class="small">${esc(h.note || "")}</div></li>`).join("")}</ul></div>
    </div>`;
  const syncDept = () => {   // a fixed type has a fixed department; out of scope has none
    const t = $("#r-type").value, dept = $("#r-dept");
    const fixed = META.fixed_routes[t];
    dept.disabled = t === META.out_of_scope || !!fixed;
    if (t === META.out_of_scope) { dept.dataset.prev = dept.value; dept.innerHTML = `<option>${esc(META.not_routed)}</option>`; return; }
    if (dept.options.length === 1 && dept.value === META.not_routed) dept.innerHTML = opts(META.departments, dept.dataset.prev);
    if (fixed) dept.value = fixed;
  };
  if ($("#r-type")) { $("#r-type").onchange = syncDept; syncDept(); }
  const review = async (body) => {
    try { await api(`/api/documents/${id}/review`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...body, by: role() }) });
      toast("Saved"); refreshBadge(); pageDoc(id); } catch (e) { toast(e.message, true); }
  };
  if ($("#accept")) $("#accept").onclick = () => review({ action: "accept" });
  if ($("#correct")) $("#correct").onclick = () => review({ action: "correct", doc_type: $("#r-type").value, department: $("#r-dept").value });
  if ($("#del")) $("#del").onclick = async () => { if (confirm("Delete this document?")) { await api("/api/documents/" + id, { method: "DELETE" }); location.hash = "#documents"; } };
}

async function pageDashboard() {
  const s = await api("/api/stats");
  const reasons = Object.fromEntries(Object.entries(s.review_reasons).map(([k, v]) => [REASONS[k] ? k.replace(/_/g, " ") : k, v]));
  view.innerHTML = `
    <div class="page-head"><div><h1>Dashboard</h1><div class="muted">${s.total} documents so far.</div></div></div>
    <div class="grid grid-4">
      <div class="card kpi"><div class="num">${s.total}</div><div class="lbl">documents</div></div>
      <div class="card kpi"><div class="num">${pct(s.auto_rate)}</div><div class="lbl">routed automatically (${s.auto_routed})</div></div>
      <div class="card kpi"><div class="num">${(s.by_status["Needs review"] || 0)}</div><div class="lbl">waiting for review</div></div>
      <div class="card kpi"><div class="num">${s.corrected} / ${s.reviewed}</div><div class="lbl">reviewed documents corrected</div></div>
    </div>
    <div class="grid grid-2">
      <div class="card"><h2>By document type</h2>${bars(s.by_type)}</div>
      <div class="card"><h2>By department</h2>${bars(s.by_department)}</div>
      <div class="card"><h2>Why documents went to review</h2>${bars(reasons)}</div>
      <div class="card"><h2>Type confidence</h2>${bars(s.confidence_buckets, { sort: false })}
        <div class="muted small" style="margin-top:8px">Median ${pct(s.median_confidence)}. Calibrated scores (T11).</div></div>
    </div>`;
}

async function pageSettings() {
  const m = META;
  view.innerHTML = `
    <div class="page-head"><div><h1>Settings</h1><div class="muted">Read from <code>configs/routing.yaml</code> and <code>configs/confidence.yaml</code>.</div></div>
      <a class="btn" href="/api/export/corrections.csv">Export reviewer corrections (CSV)</a></div>
    <div class="grid grid-2">
      <div class="card"><h2>Automatic routing thresholds</h2>
        <div class="muted small" style="margin-bottom:8px">A document goes through on its own when its calibrated confidence reaches the threshold of its type (target accuracy ${pct(m.target_accuracy)}, temperature ${m.temperature}).</div>
        <table><thead><tr><th>Type</th><th>Threshold</th></tr></thead><tbody>${Object.entries(m.thresholds).map(([t, v]) => `<tr><td>${esc(t)}</td><td>${v > 1 ? "always review" : pct(v)}</td></tr>`).join("")}
        <tr><td>Department (model)</td><td>${pct(m.department_threshold)}</td></tr></tbody></table></div>
      <div class="card"><h2>Routing table</h2><table><thead><tr><th>Type</th><th>Department</th></tr></thead><tbody>
        ${Object.entries(m.fixed_routes).map(([t, d]) => `<tr><td>${esc(t)}</td><td>${esc(d)}</td></tr>`).join("")}
        ${m.content_routed.map((t) => `<tr><td>${esc(t)}</td><td class="muted">by content (rules + model)</td></tr>`).join("")}</tbody></table>
        <h3 style="margin-top:16px">Departments</h3><div>${m.departments.map((d) => `<span class="pill pill-wait" style="margin:2px">${esc(d)}</span>`).join("")}</div></div>
    </div>`;
}

// ---------- router, role, status ----------

async function render() {
  const [page, id] = (location.hash.slice(1) || "upload").split("/");
  const allowed = { upload: "employee reviewer admin", documents: "employee reviewer admin", search: "employee reviewer admin", doc: "employee reviewer admin",
                    review: "reviewer admin", dashboard: "reviewer admin", settings: "admin" };
  document.querySelectorAll("#nav a").forEach((a) => {
    a.classList.toggle("active", a.getAttribute("href") === "#" + page);
    a.classList.toggle("hidden", !a.dataset.roles.includes(role()));
  });
  if (!(allowed[page] || "").includes(role())) { location.hash = "#upload"; return; }
  try {
    if (!META) META = await api("/api/meta");
    if (page === "upload") await pageUpload();
    else if (page === "documents") await pageDocuments(false);
    else if (page === "review") await pageDocuments(true);
    else if (page === "search") await pageSearch();
    else if (page === "doc") await pageDoc(id);
    else if (page === "dashboard") await pageDashboard();
    else if (page === "settings") await pageSettings();
  } catch (e) { view.innerHTML = `<div class="card empty">${esc(e.message)}</div>`; }
}

async function refreshBadge() {
  try { const rows = await api("/api/documents?status=Needs%20review"); $("#review-count").textContent = rows.length || ""; } catch (_) {}
}

async function pollHealth() {
  const el = $("#model-status");
  try {
    const h = await api("/api/health");
    if (h.ready) { el.textContent = "models ready"; el.className = "pill pill-ok"; return; }
    if (h.error) { el.textContent = "model error"; el.className = "pill pill-bad"; el.title = h.error; return; }
  } catch (_) {}
  setTimeout(pollHealth, 2000);
}

const urlRole = new URLSearchParams(location.search).get("role");   // e.g. /?role=admin
if (["employee", "reviewer", "admin"].includes(urlRole)) localStorage.setItem("role", urlRole);
$("#role").value = role();
$("#role").onchange = () => { localStorage.setItem("role", $("#role").value); render(); };
window.addEventListener("hashchange", render);
render(); refreshBadge(); pollHealth();
