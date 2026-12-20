/* MMed-RAG Retrieval Explorer — vanilla JS single-page frontend.
 *
 * Hash router, five views, explicit loading/empty/error states, no framework.
 * Every number rendered here comes from the /api endpoints (recorded files
 * only) — this file never computes a metric of its own.
 */
"use strict";

/* ------------------------------------------------------------------ utils */
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

async function api(path) {
  const res = await fetch(path, { headers: { Accept: "application/json" } });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body && body.detail != null) {
        detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
    } catch (_e) { /* non-JSON error body */ }
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  return res.json();
}

function errorState(message, retry) {
  const id = `err-${Math.random().toString(36).slice(2, 8)}`;
  const html = `
    <div class="state error" id="${id}" role="alert">
      <strong>Could not load this view.</strong>
      <div class="mt-8">${esc(message)}</div>
      <div class="state-actions">
        <button class="btn small" data-retry type="button">Retry</button>
      </div>
    </div>`;
  queueMicrotask(() => {
    const node = document.getElementById(id);
    if (node && retry) $("[data-retry]", node).addEventListener("click", retry);
  });
  return html;
}

function emptyState(message) {
  return `<div class="state">${esc(message)}</div>`;
}

function skeletonBlock(height = 160) {
  return `<div class="skeleton" style="height:${height}px" aria-hidden="true"></div>`;
}

function chipForSplit(split) {
  const cls = String(split).toLowerCase().startsWith("train") ? "training"
    : String(split).toLowerCase().startsWith("valid") ? "validation" : "test";
  return `<span class="chip ${cls}">${esc(split)}</span>`;
}

function chipForLabel(label) {
  if (label == null) return "";
  return `<span class="chip label${label ? 1 : 0}">glaucoma ${label}</span>`;
}

function fmtScore(text) {
  const n = Number(text);
  if (!Number.isFinite(n)) return String(text);
  return n.toFixed(6);
}

function scoreBar(score) {
  const pct = Math.max(0, Math.min(100, score * 100));
  return `
    <div class="score-line" title="cosine similarity">
      <div class="score-bar"><i style="width:${pct.toFixed(1)}%"></i></div>
      <span class="score-value">${fmtScore(score)}</span>
    </div>`;
}

/* ------------------------------------------------------- tiny markdown renderer */
function renderMd(src) {
  const lines = String(src || "").split(/\r?\n/);
  const out = [];
  let i = 0, paragraph = [], listOpen = false, codeOpen = false, codeBuf = [];

  const inline = (text) => {
    let s = esc(text);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, '<a href="$2" rel="noopener">$1</a>');
    return s;
  };
  const flushPara = () => {
    if (paragraph.length) { out.push(`<p>${inline(paragraph.join(" "))}</p>`); paragraph = []; }
  };
  const flushList = () => { if (listOpen) { out.push("</ul>"); listOpen = false; } };

  while (i < lines.length) {
    const line = lines[i];
    if (codeOpen) {
      if (line.trimStart().startsWith("```")) { out.push(`<pre><code>${esc(codeBuf.join("\n"))}</code></pre>`); codeBuf = []; codeOpen = false; }
      else codeBuf.push(line);
      i += 1; continue;
    }
    if (line.trimStart().startsWith("```")) { flushPara(); flushList(); codeOpen = true; i += 1; continue; }

    // table block: header row + separator row
    if (/^\s*\|.*\|\s*$/.test(line) && i + 1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1])) {
      flushPara(); flushList();
      const cells = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const head = cells(line);
      i += 2;
      const rows = [];
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) { rows.push(cells(lines[i])); i += 1; }
      out.push("<table><thead><tr>" + head.map((c) => `<th>${inline(c)}</th>`).join("") + "</tr></thead><tbody>"
        + rows.map((r) => "<tr>" + r.map((c) => `<td>${inline(c)}</td>`).join("") + "</tr>").join("")
        + "</tbody></table>");
      continue;
    }

    const heading = /^(#{1,4})\s+(.*)$/.exec(line);
    if (heading) { flushPara(); flushList(); out.push(`<h${heading[1].length}>${inline(heading[2])}</h${heading[1].length}>`); i += 1; continue; }

    if (/^\s*>\s?/.test(line)) { flushPara(); flushList(); out.push(`<blockquote>${inline(line.replace(/^\s*>\s?/, ""))}</blockquote>`); i += 1; continue; }

    if (/^\s*[-*]\s+/.test(line)) {
      flushPara();
      if (!listOpen) { out.push("<ul>"); listOpen = true; }
      out.push(`<li>${inline(line.replace(/^\s*[-*]\s+/, ""))}</li>`);
      i += 1; continue;
    }

    if (!line.trim()) { flushPara(); flushList(); i += 1; continue; }

    flushList();
    paragraph.push(line.trim());
    i += 1;
  }
  if (codeOpen) out.push(`<pre><code>${esc(codeBuf.join("\n"))}</code></pre>`);
  flushPara(); flushList();
  return `<div class="md">${out.join("\n")}</div>`;
}

function flatten(obj, prefix = "", rows = []) {
  if (obj == null) return rows;
  if (typeof obj !== "object") { rows.push([prefix || "value", obj]); return rows; }
  for (const [k, v] of Object.entries(obj)) {
    const key = prefix ? `${prefix}.${k}` : k;
    if (v != null && typeof v === "object" && !Array.isArray(v)) flatten(v, key, rows);
    else rows.push([key, Array.isArray(v) ? JSON.stringify(v) : v]);
  }
  return rows;
}

function kvTable(rows) {
  return `<div class="table-wrap"><table class="data"><tbody>${
    rows.map(([k, v]) => `<tr><th>${esc(k)}</th><td class="${
      typeof v === "string" && v.length > 40 ? "mono" : ""
    }">${esc(typeof v === "object" ? JSON.stringify(v) : v)}</td></tr>`).join("")
  }</tbody></table></div>`;
}

/* ------------------------------------------------------------------ modal */
let modalCleanup = null;

function openModal(inner, { wide = false } = {}) {
  closeModal();
  const root = $("#modal-root");
  const lastFocus = document.activeElement;
  root.innerHTML = `
    <div class="modal-backdrop">
      <div class="modal${wide ? " wide" : ""}" role="dialog" aria-modal="true" aria-label="Detail">
        <button class="modal-close" type="button" aria-label="Close dialog">×</button>
        ${inner}
      </div>
    </div>`;
  const backdrop = $(".modal-backdrop", root);
  const closeBtn = $(".modal-close", root);
  const onKey = (ev) => { if (ev.key === "Escape") closeModal(); };
  backdrop.addEventListener("click", (ev) => { if (ev.target === backdrop) closeModal(); });
  closeBtn.addEventListener("click", closeModal);
  document.addEventListener("keydown", onKey);
  closeBtn.focus();
  modalCleanup = () => {
    document.removeEventListener("keydown", onKey);
    root.innerHTML = "";
    if (lastFocus && lastFocus.focus) lastFocus.focus();
  };
}

function closeModal() {
  if (modalCleanup) { modalCleanup(); modalCleanup = null; }
}

function openLightbox(url, caption) {
  openModal(`
    <h2>${esc(caption)}</h2>
    <div class="modal-sub">Original image, as stored in the dataset (664×512 grayscale).</div>
    <div class="zoom-img"><img src="${esc(url)}" alt="${esc(caption)}"></div>
  `, { wide: true });
}

/* ------------------------------------------------------------------ router */
const views = {
  dashboard: renderDashboard,
  explorer: renderExplorer,
  evaluation: renderEvaluation,
  dataset: renderDataset,
  about: renderAbout,
};

function currentView() {
  const name = location.hash.replace(/^#\/?/, "");
  return views[name] ? name : "dashboard";
}

async function route() {
  const name = currentView();
  closeModal();
  $$("[data-nav]").forEach((a) => {
    if (a.dataset.nav === name) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  const root = $("#view-root");
  root.innerHTML = skeletonBlock(240);
  try {
    await views[name](root);
  } catch (err) {
    root.innerHTML = errorState(err.message || String(err), () => route());
  }
}

window.addEventListener("hashchange", () => { route(); });

/* -------------------------------------------------------------- Dashboard */
async function renderDashboard(root) {
  const data = await api("/api/dashboard");
  if (data.demo) showDemoBanner();

  const splitRows = Object.entries(data.counts)
    .filter(([k]) => k !== "records")
    .map(([name, n]) => `<div class="bar-row"><span class="bar-label">${esc(name)}</span>
      <div class="bar"><i style="width:${((n / data.counts.records) * 100).toFixed(1)}%"></i></div>
      <span class="bar-val">${n}</span></div>`).join("");

  const p2 = data.p2 || {};
  const p1 = data.p1 || {};
  const emb = data.embeddings || {};
  const ret = data.retrieval || {};

  root.innerHTML = `
    <div class="page-head">
      <h1>Experiment dashboard</h1>
      <p>Overview of the frozen M1 retrieval experiment. Every figure below is read from
      recorded artifacts — this application does not train, embed, rank, or evaluate anything.</p>
    </div>

    <div class="grid cols-3">
      <section class="card">
        <h2>Dataset <span class="sub">FairVLMed</span></h2>
        <div class="stat-value">${esc(data.dataset.records_total)}<span class="unit">NPZ records</span></div>
        <div class="stat-label">7,000 train · 1,000 validation · 2,000 test (full dataset)</div>
        <div class="mt-8">${splitRows}</div>
        <div class="stat-sub">Image: <code>slo_fundus</code>, 664×512 uint8 grayscale · root:
          <span class="mono">${esc(data.dataset.root)}</span>
          <span class="chip ${data.dataset.root_present ? "ok" : "warn"}">${data.dataset.root_present ? "present" : "missing"}</span>
        </div>
        <p class="mt-8"><a href="#/dataset">Open Dataset Explorer →</a></p>
      </section>

      <section class="card">
        <h2>Embedding model</h2>
        <div class="stat-value" style="font-size:22px">RN50-CC12M</div>
        <div class="stat-label">OpenCLIP RN50 pre-trained baseline · FP32 · precomputed once</div>
        <dl class="kv mt-8">
          <dt>Vector shape</dt><dd class="mono">${emb.shape ? esc(emb.shape.join(" × ")) : "header unavailable"}</dd>
          <dt>File</dt><dd class="mono">${esc(emb.path)}</dd>
          <dt>Status</dt><dd><span class="chip ${emb.present ? "ok" : "warn"}">${emb.present ? "present" : "not found"}</span></dd>
        </dl>
        <div class="stat-sub">No fine-tuning is performed by this application; embeddings are read-only inputs.</div>
      </section>

      <section class="card">
        <h2>Retrieval backend</h2>
        <div class="stat-value" style="font-size:22px">${esc(ret.backend)}</div>
        <div class="stat-label">cosine similarity · top-15 neighbours · frozen rankings</div>
        <dl class="kv mt-8">
          <dt>Rankings file</dt><dd class="mono">${esc(ret.rankings_path)}</dd>
          <dt>Mode</dt><dd><span class="chip ok">precomputed — never rerun</span></dd>
        </dl>
        <div class="stat-sub">The explorer serves <code>rankings.jsonl</code> exactly as recorded;
        no query vector is ever scored at request time.</div>
      </section>

      <section class="card">
        <h2>P1 — image→text retrieval</h2>
        ${p1.present
          ? `<div class="stat-value" style="font-size:20px">Recorded report</div>
             <div class="stat-label">Frozen P1 summary found</div>
             <p class="mt-8"><a href="#/evaluation">Open Evaluation →</a></p>`
          : `<div class="stat-value" style="font-size:20px">No report found</div>
             <div class="stat-label">No P1 <code>summary.json</code> discovered under the artifact root —
             this page never fabricates metrics.</div>`}
      </section>

      <section class="card">
        <h2>P2 — glaucoma kNN label transfer</h2>
        ${p2.present ? `
          <div class="stat-value">${Number(p2.auroc).toFixed(6)}<span class="unit">AUROC</span></div>
          <div class="stat-label">${esc(p2.n_queries)} held-out test queries · backend ${esc(p2.backend || "—")} ·
            ${esc(p2.ranked_queries)} ranked</div>
          <div class="stat-sub">Ranking quality of neighbour-label transfer — <strong>not</strong> diagnostic accuracy.</div>
          <p class="mt-8"><a href="#/evaluation">Open Evaluation →</a></p>`
        : `<div class="stat-value" style="font-size:20px">Summary not found</div>
           <div class="stat-label">P2 <code>summary.json</code> missing — nothing is shown rather than guessed.</div>`}
      </section>

      <section class="card">
        <h2>Research limitations</h2>
        <ul style="margin:6px 0 0; padding-left:18px; font-size:13.5px; color:#273244">
          ${(data.limitations || []).map((l) => `<li style="margin-bottom:6px">${esc(l)}</li>`).join("")}
        </ul>
        <p class="mt-8"><a href="#/about">About &amp; Methodology →</a></p>
      </section>
    </div>

    <section class="card mt-16">
      <h2>Start here</h2>
      <div class="grid cols-3">
        <div><strong><a href="#/explorer">Retrieval Explorer</a></strong>
          <div class="muted" style="font-size:13px">Pick a held-out test image, inspect its frozen top-5 training neighbours.</div></div>
        <div><strong><a href="#/evaluation">Evaluation</a></strong>
          <div class="muted" style="font-size:13px">Recorded P1/P2 reports, provenance, and metric explanations.</div></div>
        <div><strong><a href="#/dataset">Dataset Explorer</a></strong>
          <div class="muted" style="font-size:13px">Splits, filename search, label distribution, previews.</div></div>
      </div>
    </section>`;
}

/* --------------------------------------------------------------- Explorer */
const ex = {
  search: "",
  windowSize: 200,
  offset: 0,
  items: [],
  total: 0,
  qi: -1,
  ranking: null,
  inflight: null,
  listLoading: false,
};

function exCounter() {
  if (ex.qi < 0 || !ex.items.length) return "— / —";
  return `${ex.offset + ex.qi + 1} / ${ex.total}`;
}

async function renderExplorer(root) {
  root.innerHTML = `
    <div class="page-head">
      <h1>Retrieval Explorer</h1>
      <p>Select a held-out <strong>test</strong> image and inspect the precomputed top-5
      <strong>training</strong> neighbours. Rankings are read from the frozen
      <code>rankings.jsonl</code> — never recomputed.</p>
    </div>

    <div class="toolbar">
      <label class="muted" for="ex-search" style="font-size:13.5px">Filename search</label>
      <input class="search" id="ex-search" type="search" placeholder="e.g. data_00123" autocomplete="off">
      <div class="spacer"></div>
      <button class="btn" id="ex-prev" type="button" aria-label="Previous query">◀ Prev</button>
      <strong id="ex-counter" aria-live="polite" style="min-width:96px; text-align:center">— / —</strong>
      <button class="btn" id="ex-next" type="button" aria-label="Next query">Next ▶</button>
    </div>

    <div class="query-layout">
      <section class="card query-card" id="ex-query" aria-label="Selected query"></section>
      <section class="card results-card" id="ex-results" aria-label="Retrieved neighbours"></section>
    </div>`;

  $("#ex-prev").addEventListener("click", () => exStep(-1));
  $("#ex-next").addEventListener("click", () => exStep(1));
  let debounce = null;
  $("#ex-search").addEventListener("input", (ev) => {
    clearTimeout(debounce);
    debounce = setTimeout(() => {
      ex.search = ev.target.value.trim();
      ex.offset = 0;
      exReload({ start: "first" });
    }, 350);
  });
  await exReload({ start: "first" });
}

async function exReload({ start = "first" } = {}) {
  if (ex.inflight) ex.inflight.abort();
  const ctrl = new AbortController();
  ex.inflight = ctrl;
  $("#ex-query").innerHTML = skeletonBlock(240);
  $("#ex-results").innerHTML = skeletonBlock(240);
  try {
    const params = new URLSearchParams({
      search: ex.search, offset: String(ex.offset), limit: String(ex.windowSize),
    });
    const list = await api(`/api/queries?${params}`);
    if (ctrl.signal.aborted) return;
    ex.total = list.total;
    ex.items = list.items;
    if (!list.items.length) ex.qi = -1;
    else if (start === "last") ex.qi = list.items.length - 1;
    else ex.qi = 0;
    $("#ex-counter").textContent = exCounter();
    if (ex.qi < 0) {
      $("#ex-query").innerHTML = emptyState(
        ex.search ? `No test query filename matches “${ex.search}”.` : "No test queries available."
      );
      $("#ex-results").innerHTML = emptyState("Nothing retrieved yet.");
      return;
    }
    await exShow();
  } catch (err) {
    if (ctrl.signal.aborted || err.name === "AbortError") return;
    $("#ex-query").innerHTML = errorState(err.message, () => exReload({ start }));
    $("#ex-results").innerHTML = "";
  }
}

async function exShow() {
  const item = ex.items[ex.qi];
  if (!item) return;
  $("#ex-counter").textContent = exCounter();

  // Query card (data already in hand from the list).
  $("#ex-query").innerHTML = `
    <div class="role">Held-out test query</div>
    <h2>${esc(item.filename)}</h2>
    <div class="meta-row" style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px">
      ${chipForSplit(item.split)}
      <span class="chip mono">row ${item.row}</span>
      ${item.ranked ? '<span class="chip ok">ranking recorded</span>' : '<span class="chip warn">no ranking</span>'}
    </div>
    <div class="thumb-frame" data-full="/api/images/${item.row}?size=full" tabindex="0" role="button"
         aria-label="Enlarge query image ${esc(item.filename)}">
      <img src="${esc(item.thumb_url)}" alt="Fundus image for query ${esc(item.filename)}" loading="lazy">
      <span class="zoom-hint">click to enlarge</span>
    </div>
    <p class="muted" style="font-size:12.5px; margin-bottom:0">
      Query image is shown for orientation only; retrieval used its precomputed embedding.
    </p>`;
  wireThumbFrames($("#ex-query"));

  if (!item.ranked) {
    $("#ex-results").innerHTML = emptyState(
      "The frozen run has no recorded ranking for this query."
    );
    return;
  }

  $("#ex-results").innerHTML = `
    <div class="results-head">
      <h2>Top-5 retrieved neighbours</h2>
      <span class="sub">training corpus · cosine similarity · served as recorded</span>
    </div>
    ${skeletonBlock(220)}`;

  if (ex.inflight) ex.inflight.abort();
  const ctrl = new AbortController();
  ex.inflight = ctrl;
  try {
    const ranking = await api(`/api/queries/${item.row}/ranking?k=5`);
    if (ctrl.signal.aborted) return;
    ex.ranking = ranking;
    const grid = ranking.neighbors.map((n) => `
      <button class="neighbor" type="button" data-row="${n.id}"
              aria-label="Open detail for neighbour rank ${n.rank}, ${esc(n.filename)}">
        <span class="rank">#${n.rank}</span>
        <span class="thumb-frame" style="cursor:default">
          <img src="${esc(n.thumb_url)}" alt="Fundus image ${esc(n.filename)}" loading="lazy">
        </span>
        <span class="filename">${esc(n.filename)}</span>
        ${scoreBar(n.score)}
        <span class="meta-row">${chipForSplit(n.split)}<span class="chip mono">id ${n.id}</span></span>
      </button>`).join("");
    $("#ex-results").innerHTML = `
      <div class="results-head">
        <h2>Top-5 retrieved neighbours</h2>
        <span class="sub">training corpus · cosine similarity · served as recorded</span>
      </div>
      <div class="neighbor-grid">${grid}</div>
      <p class="muted mt-16" style="font-size:12.5px; margin-bottom:0">
        Click a neighbour for detail. Scores are the recorded cosine similarities
        (full stored precision); the bar is a visual aid only.
      </p>`;
    $$(".neighbor", $("#ex-results")).forEach((btn) => {
      btn.addEventListener("click", () => openNeighborDetail(Number(btn.dataset.row)));
    });
  } catch (err) {
    if (ctrl.signal.aborted || err.name === "AbortError") return;
    $("#ex-results").innerHTML = errorState(err.message, () => exShow());
  }
}

async function exStep(delta) {
  if (ex.total === 0 || ex.qi < 0) return;
  if (delta < 0) {
    if (ex.qi > 0) { ex.qi -= 1; await exShow(); return; }
    if (ex.offset > 0) {
      ex.offset = Math.max(0, ex.offset - ex.windowSize);
      await exReload({ start: "last" });
    }
    return;
  }
  if (ex.qi < ex.items.length - 1) { ex.qi += 1; await exShow(); return; }
  if (ex.offset + ex.items.length < ex.total) {
    ex.offset += ex.windowSize;
    await exReload({ start: "first" });
  }
}

function wireThumbFrames(scope) {
  $$(".thumb-frame[data-full]", scope).forEach((frame) => {
    const open = () => {
      const item = ex.items[ex.qi];
      openLightbox(frame.dataset.full, item ? `Query image — ${item.filename}` : "Image");
    };
    frame.addEventListener("click", open);
    frame.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); open(); }
    });
  });
}

async function openNeighborDetail(row) {
  const n = (ex.ranking && ex.ranking.neighbors || []).find((x) => x.id === row);
  const query = ex.items[ex.qi];
  openModal(`
    <h2>${esc(n ? n.filename : `row ${row}`)}</h2>
    <div class="modal-sub">
      Retrieved neighbour #${n ? n.rank : "?"} for query
      <strong>${esc(query ? query.filename : "")}</strong> · training corpus · not a diagnosis
    </div>
    <div class="zoom-img"><img src="/api/images/${row}?size=full" alt="Fundus image for row ${row}"></div>
    <dl class="kv mt-16">
      <dt>Filename</dt><dd class="mono">${esc(n ? n.filename : "—")}</dd>
      <dt>Corpus id (row)</dt><dd>${row}</dd>
      <dt>Split</dt><dd>${n ? esc(n.split) : "Training"}</dd>
      <dt>Cosine similarity</dt><dd class="mono">${n ? esc(n.score_text) : "—"}</dd>
      <dt>Rank in list</dt><dd>#${n ? n.rank : "—"}</dd>
    </dl>
    <div class="modal-actions">
      <button class="btn primary" id="nb-meta" type="button">Show demographics</button>
    </div>
    <div id="nb-meta-out" class="mt-16"></div>
  `, { wide: true });

  $("#nb-meta").addEventListener("click", async () => {
    const out = $("#nb-meta-out");
    out.innerHTML = skeletonBlock(120);
    try {
      const detail = await api(`/api/records/${row}?meta=1`);
      const meta = detail.metadata || {};
      out.innerHTML = `
        <div class="card" style="box-shadow:none">
          <h3>Demographics <span class="sub">sensitive fields — shown only on request</span></h3>
          ${kvTable(Object.entries(meta))}
          ${detail.glaucoma_label != null
            ? `<p class="mt-8">${chipForLabel(detail.glaucoma_label)}
               <span class="muted" style="font-size:12.5px"> dataset label for this corpus image —
               it describes the stored record, not a diagnosis of anyone.</span></p>` : ""}
        </div>`;
      $("#nb-meta").disabled = true;
    } catch (err) {
      out.innerHTML = errorState(err.message, () => $("#nb-meta").click());
    }
  });
}

/* ------------------------------------------------------------- Evaluation */
async function renderEvaluation(root) {
  const data = await api("/api/evaluation");
  const p2 = data.p2 || {};
  const p1 = data.p1 || {};

  const p2Body = p2.present ? `
    <div class="grid cols-3" style="margin-bottom:14px">
      <div>
        <div class="stat-value">${Number(p2.auroc).toFixed(6)}<span class="unit">AUROC</span></div>
        <div class="stat-label">P2 glaucoma kNN label-transfer ranking quality</div>
      </div>
      <div>
        <div class="stat-value">${esc(p2.n_queries)}<span class="unit">test queries</span></div>
        <div class="stat-label">held-out set, 7,000-image corpus</div>
      </div>
      <div>
        <div class="stat-value" style="font-size:22px">${esc(p2.backend || "—")}</div>
        <div class="stat-label">recorded ranking backend</div>
      </div>
    </div>

    <dl class="kv">
      <dt>Plan digest</dt><dd class="mono">${esc(p2.plan_digest || "—")}</dd>
      <dt>Rankings SHA-256</dt><dd class="mono">${esc(p2.rankings_sha256 || "—")}</dd>
      <dt>Summary schema</dt><dd class="mono">${esc(p2.schema || "—")}</dd>
      <dt>Report</dt><dd class="mono">${esc((p2.files || {}).report || "—")}</dd>
      <dt>Provenance</dt><dd class="mono">${esc((p2.files || {}).provenance || "—")}</dd>
    </dl>

    ${p2.consistency ? (p2.consistency.performed ? `
      <p class="mt-8"><span class="chip ok">metric consistency verified</span>
        <span class="muted" style="font-size:12.5px"> AUROC recomputed from rankings + labels =
        ${Number(p2.consistency.recomputed_auroc).toFixed(6)} = reported value
        (abs diff ${p2.consistency.abs_diff}, k=${p2.consistency.k}).</span></p>`
      : `<p class="mt-8"><span class="chip warn">consistency check skipped</span>
        <span class="muted" style="font-size:12.5px"> ${esc(p2.consistency.reason || "")}</span></p>`) : ""}

    ${p2.report_md ? `<h3 class="mt-16">Recorded report</h3>${renderMd(p2.report_md)}` : ""}

    ${p2.provenance ? `
      <h3 class="mt-16">Provenance <span class="sub">read verbatim, never modified</span></h3>
      ${kvTable(flatten(p2.provenance).map(([k, v]) => [k, v]))}` : ""}
  ` : `
    ${emptyState("P2 summary.json not found — nothing is displayed rather than estimated.")}
    <p class="muted mt-8" style="font-size:13px">Expected files:
      <span class="mono">${esc((p2.files || {}).summary || "runs/p2-full-20261220/summary.json")}</span>,
      <span class="mono">rankings.jsonl</span>, <span class="mono">report.md</span>.
      Configure with <span class="mono">M1_APP_P2_RUN</span>.</p>`;

  const p1Body = p1.present ? `
    <dl class="kv">
      <dt>Run directory</dt><dd class="mono">${esc(p1.run_dir)}</dd>
    </dl>
    <div class="mt-8">${kvTable(flatten(p1.summary || {}).map(([k, v]) => [k, v]))}</div>
    ${p1.report_md ? `<h3 class="mt-16">Recorded P1 report</h3>${renderMd(p1.report_md)}` : ""}
  ` : `
    ${emptyState("No recorded P1 report found — this page never computes or invents P1 metrics.")}
    <p class="muted mt-8" style="font-size:13px">The application auto-discovers
      <span class="mono">&lt;artifact_root&gt;/*/summary.json</span> with
      <span class="mono">track: "P1"</span>, or an explicit
      <span class="mono">M1_APP_P1_RUN</span> directory containing
      <span class="mono">summary.json</span> + <span class="mono">report.md</span>.</p>`;

  root.innerHTML = `
    <div class="page-head">
      <h1>Evaluation — recorded artifacts only</h1>
      <p>Figures below are read from frozen files written by
      <code>tools/m1_s4.py score/report</code>. Nothing on this page is computed by the
      application, except one verification pass (described under “Metric explanations”).</p>
    </div>

    <div class="grid cols-2">
      <section class="card">
        <h2>P2 — glaucoma kNN (confirmatory) ${p2.present ? '<span class="chip ok">recorded</span>' : '<span class="chip warn">absent</span>'}</h2>
        ${p2Body}
      </section>

      <section class="card">
        <h2>P1 — image→text retrieval ${p1.present ? '<span class="chip ok">recorded</span>' : '<span class="chip warn">absent</span>'}</h2>
        ${p1Body}
      </section>
    </div>

    <section class="card mt-16">
      <h2>Metric explanations</h2>
      <dl class="kv">
        <dt>P2 AUROC</dt>
        <dd>Probability that a randomly chosen glaucoma-positive test image receives a higher
        top-5 neighbour-label fraction than a randomly chosen glaucoma-negative one (ties count
        as half). It measures <strong>retrieval ranking quality of label transfer</strong> —
        it is <strong>not</strong> diagnostic accuracy and supports no clinical claim.</dd>
        <dt>Verification pass</dt>
        <dd>When labels are present, the page recomputes AUROC from
        <code>rankings.jsonl</code> + <code>corpus_labels.json</code>/<code>test_labels.json</code>
        using the pipeline's own <code>glaucoma_fraction</code> + <code>auroc</code> and requires
        it to equal <code>summary.json</code> (tolerance 1e-12). A mismatch serves a 503 instead
        of a number.</dd>
        <dt>P1 R@k</dt>
        <dd>Recall@k over the frozen image→text pairs: fraction of queries whose paired
        <code>gpt4_summary</code> text appears in the top-k stored neighbours.
        MRR@10 is the mean reciprocal rank of the paired text within the top 10.
        Pooled numbers aggregate all 7,000 image queries.</dd>
        <dt>Backend</dt>
        <dd>The ranking backend recorded in the frozen summary (NumPy cosine in this run).
        The application serves rankings as bytes from disk — it never re-ranks.</dd>
      </dl>
    </section>`;
}

/* ---------------------------------------------------------------- Dataset */
const ds = { split: "", search: "", offset: 0, limit: 25, total: 0, items: [], stats: null };

async function renderDataset(root) {
  root.innerHTML = `
    <div class="page-head">
      <h1>Dataset Explorer</h1>
      <p>Files listed from <code>records.json</code> (row order = embedding order).
      Demographic metadata is hidden by default and only fetched per-record on request.</p>
    </div>

    <div class="grid cols-2" id="ds-stats">
      <section class="card">${skeletonBlock(150)}</section>
      <section class="card">${skeletonBlock(150)}</section>
    </div>

    <div class="toolbar mt-16">
      <div role="group" aria-label="Filter by split" style="display:flex; gap:6px; flex-wrap:wrap">
        ${["", "train", "validation", "test"].map((s) => `
          <button class="btn small ${ds.split === s ? "primary" : ""}" data-split="${s}" type="button">
            ${s === "" ? "All" : s[0].toUpperCase() + s.slice(1)}
          </button>`).join("")}
      </div>
      <input class="search" id="ds-search" type="search" placeholder="filename contains…"
             value="${esc(ds.search)}" autocomplete="off">
      <div class="spacer"></div>
      <div class="pager" id="ds-pager"></div>
    </div>

    <section class="card" id="ds-table">${skeletonBlock(260)}</section>`;

  $$("[data-split]").forEach((btn) => btn.addEventListener("click", () => {
    ds.split = btn.dataset.split;
    ds.offset = 0;
    renderDataset(root);
  }));
  let debounce = null;
  $("#ds-search").addEventListener("input", (ev) => {
    clearTimeout(debounce);
    debounce = setTimeout(() => {
      ds.search = ev.target.value.trim();
      ds.offset = 0;
      dsLoadTable();
    }, 350);
  });

  try {
    ds.stats = await api("/api/dataset/stats");
    renderStats();
  } catch (err) {
    $("#ds-stats").innerHTML = errorState(err.message, () => renderDataset(root));
  }
  await dsLoadTable();
}

function renderStats() {
  const s = ds.stats;
  const splitBars = Object.entries(s.splits).map(([name, n]) => `
    <div class="bar-row"><span class="bar-label">${esc(name)}</span>
      <div class="bar"><i style="width:${((n / s.records_total) * 100).toFixed(1)}%"></i></div>
      <span class="bar-val">${n}</span></div>`).join("");

  let labelHtml = "";
  if (s.label_distribution) {
    const rows = [];
    for (const [split, dist] of Object.entries(s.label_distribution)) {
      if (dist && dist.note) { rows.push(`<div class="bar-row"><span class="bar-label">${esc(split)}</span>
        <span class="muted" style="font-size:12.5px">${esc(dist.note)}</span></div>`); continue; }
      if (!dist) continue;
      const total = dist.label_0 + dist.label_1 || 1;
      rows.push(`
        <div class="bar-row"><span class="bar-label">${esc(split)} · label 0</span>
          <div class="bar"><i style="width:${((dist.label_0 / total) * 100).toFixed(1)}%"></i></div>
          <span class="bar-val">${dist.label_0}</span></div>
        <div class="bar-row"><span class="bar-label">${esc(split)} · label 1</span>
          <div class="bar alt"><i style="width:${((dist.label_1 / total) * 100).toFixed(1)}%"></i></div>
          <span class="bar-val">${dist.label_1}</span></div>`);
    }
    labelHtml = rows.join("");
  } else {
    labelHtml = `<p class="muted" style="font-size:13px">Label files not found — distribution not shown.</p>`;
  }

  $("#ds-stats").innerHTML = `
    <section class="card">
      <h2>Splits <span class="sub">from records.json</span></h2>
      ${splitBars}
      <div class="stat-sub">${esc(s.records_total)} total · image member
        <code>${esc(s.image.member)}</code>, ${esc(s.image.dims)} ${esc(s.image.dtype)}</div>
    </section>
    <section class="card">
      <h2>Glaucoma label distribution <span class="sub">recorded label files</span></h2>
      ${labelHtml}
      <div class="stat-sub">Labels describe stored records for retrieval evaluation only —
        never a diagnosis.</div>
    </section>`;
}

async function dsLoadTable() {
  const table = $("#ds-table");
  if (!table) return;
  table.innerHTML = skeletonBlock(260);
  try {
    const params = new URLSearchParams({
      split: ds.split, search: ds.search,
      offset: String(ds.offset), limit: String(ds.limit),
    });
    const list = await api(`/api/dataset?${params}`);
    ds.total = list.total;
    ds.items = list.items;
    const from = ds.total === 0 ? 0 : ds.offset + 1;
    const to = Math.min(ds.offset + ds.limit, ds.total);
    $("#ds-pager").innerHTML = `
      <button class="btn small" id="ds-prev" type="button" ${ds.offset === 0 ? "disabled" : ""}>◀</button>
      <span>${from}–${to} of ${ds.total}</span>
      <button class="btn small" id="ds-next" type="button" ${to >= ds.total ? "disabled" : ""}>▶</button>`;
    $("#ds-prev").addEventListener("click", () => { ds.offset = Math.max(0, ds.offset - ds.limit); dsLoadTable(); });
    $("#ds-next").addEventListener("click", () => { ds.offset += ds.limit; dsLoadTable(); });

    if (!list.items.length) {
      table.innerHTML = emptyState(
        ds.search ? `No record filename contains “${ds.search}”.` : "No records in this split."
      );
      return;
    }
    table.innerHTML = `
      <div class="table-wrap"><table class="data">
        <thead><tr><th>Image</th><th>Row</th><th>Filename</th><th>Split</th><th>Label</th></tr></thead>
        <tbody>
          ${list.items.map((it) => `
            <tr class="row-click" data-row="${it.row}" tabindex="0"
                aria-label="Preview ${esc(it.filename)}">
              <td><img src="${esc(it.thumb_url)}" alt="" loading="lazy"></td>
              <td class="mono">${it.row}</td>
              <td class="mono">${esc(it.filename)}</td>
              <td>${chipForSplit(it.split)}</td>
              <td>${it.glaucoma_label != null ? chipForLabel(it.glaucoma_label) : '<span class="muted">—</span>'}</td>
            </tr>`).join("")}
        </tbody>
      </table></div>
      <p class="muted" style="font-size:12.5px">Click a row for the full-size preview.
        Demographics require an explicit request inside the preview.</p>`;

    $$("tr.row-click", table).forEach((tr) => {
      const open = () => openDatasetPreview(Number(tr.dataset.row));
      tr.addEventListener("click", open);
      tr.addEventListener("keydown", (ev) => { if (ev.key === "Enter") open(); });
    });
  } catch (err) {
    table.innerHTML = errorState(err.message, () => dsLoadTable());
  }
}

async function openDatasetPreview(row) {
  openModal(`
    <h2>Loading…</h2>
    <div class="modal-sub">row ${row}</div>
    ${skeletonBlock(300)}
  `, { wide: true });
  try {
    const detail = await api(`/api/records/${row}`);
    openModal(`
      <h2>${esc(detail.filename)}</h2>
      <div class="modal-sub">${chipForSplit(detail.split)} · row ${detail.row}
        ${detail.is_test_query ? '<span class="chip test">held-out test</span>' : ""}</div>
      <div class="zoom-img"><img src="${esc(detail.image_url)}" alt="Fundus image ${esc(detail.filename)}"></div>
      <div class="modal-actions">
        <button class="btn primary" id="ds-meta" type="button">Show demographics</button>
      </div>
      <div id="ds-meta-out" class="mt-16"></div>
    `, { wide: true });
    $("#ds-meta").addEventListener("click", async () => {
      const out = $("#ds-meta-out");
      out.innerHTML = skeletonBlock(120);
      try {
        const full = await api(`/api/records/${row}?meta=1`);
        out.innerHTML = `
          <div class="card" style="box-shadow:none">
            <h3>Demographics <span class="sub">sensitive — shown only on request</span></h3>
            ${kvTable(Object.entries(full.metadata || {}))}
            ${full.glaucoma_label != null ? `<p class="mt-8">${chipForLabel(full.glaucoma_label)}</p>` : ""}
          </div>`;
        $("#ds-meta").disabled = true;
      } catch (err) {
        out.innerHTML = errorState(err.message, () => $("#ds-meta").click());
      }
    });
  } catch (err) {
    openModal(`<h2>Could not load record</h2>${errorState(err.message, () => openDatasetPreview(row))}`);
  }
}

/* ------------------------------------------------------------------ About */
async function renderAbout(root) {
  root.innerHTML = `
    <div class="page-head">
      <h1>About &amp; Methodology</h1>
      <p>What this application is, what the experiment did, and what it deliberately does not claim.</p>
    </div>

    <div class="prose">
      <div class="callout">
        <strong>Research demonstration only. Not intended for diagnosis, clinical decisions, or patient care.</strong>
        Retrieval label-transfer is a research proxy for ranking quality — it is not clinical
        diagnosis, and no output of this application should ever be used for patient care.
      </div>

      <h2>Dataset</h2>
      <p><strong>FairVLMed</strong> — 10,000 retinal OCT/fundus records in NPZ containers
      (7,000 training · 1,000 validation · 2,000 held-out test). Each record carries a
      <code>slo_fundus</code> image (664×512 uint8 grayscale), demographics
      (age, gender, race, ethnicity, language, marital status), and a glaucoma label.
      The dataset is licensed <strong>CC BY-NC-ND 4.0</strong>: local research use only —
      no redistribution, no derivatives, and it never leaves this machine through this
      application (there are no upload endpoints).</p>

      <h2>Embedding extraction</h2>
      <p>Images are embedded once, offline, with a <strong>pretrained OpenCLIP
      RN50-CC12M</strong> encoder in FP32 (10,000 × 1024 float32 vectors). This application
      does not run the encoder; it reads the precomputed <code>embeddings.npy</code> header
      for display only. The checkpoint is the frozen baseline — it is
      <strong>not</strong> a fine-tuned MMed-RAG model, and nothing here fine-tunes it.</p>

      <h2>Retrieval approach</h2>
      <p>Neighbours are found by cosine similarity over the frozen embeddings with a NumPy
      backend, and the top-15 per query were written to <code>rankings.jsonl</code> during
      the frozen run. The explorer <strong>serves those bytes as recorded</strong>: no query
      embedding is loaded, no similarity is computed, no ranking is ever re-run or edited.</p>

      <h2>Experiment design (P1 / P2)</h2>
      <ul>
        <li><strong>P1 — image→text retrieval.</strong> 7,000 training images query a corpus
        of their paired <code>gpt4_summary</code> texts; endpoints are Recall@1/5/10 and
        MRR@10 (pooled primary). Reported only when a recorded P1 <code>summary.json</code>
        is present.</li>
        <li><strong>P2 — glaucoma kNN label transfer (confirmatory).</strong> Each of the
        2,000 held-out test images retrieves its top-5 training neighbours; the fraction of
        neighbours labelled glaucoma becomes the score, and AUROC over those scores against
        the recorded test labels is the endpoint (≈0.642676 in the frozen run, backend
        NumPy). The Evaluation page recomputes this value from the recorded files and
        refuses to display anything if it disagrees.</li>
      </ul>

      <h2>What this application does NOT do</h2>
      <ul>
        <li>No diagnosis, triage, or clinical decision support of any kind.</li>
        <li>No training, embedding extraction, or evaluation runs — the frozen P1/P2
        results are inputs, never outputs.</li>
        <li>No uploads: dataset images, embeddings, and checkpoints stay local.</li>
        <li>No fabrication: if a recorded file is missing, the page says so instead of
        showing a placeholder number.</li>
        <li>No claim that AUROC ≈ 0.6427 is "diagnostic accuracy" — it is a retrieval
        ranking metric on a research dataset.</li>
      </ul>

      <h2>Limitations</h2>
      <ul>
        <li>Single dataset, single modality (Slo fundus); no external validation,
        no reader study, no clinical ground truth beyond recorded labels.</li>
        <li>Label transfer measures corpus label structure, not patient outcomes.</li>
        <li>Validation-split results are unlabelled in this release.</li>
        <li>The baseline encoder was never fine-tuned for this task.</li>
        <li>Rankings are frozen: the app reflects the experiment as run, warts and all.</li>
      </ul>

      <h2>Provenance</h2>
      <p>Every displayed artifact is a file with a path shown next to it:
      <code>records.json</code>, <code>embeddings.npy</code>, <code>rankings.jsonl</code>,
      <code>summary.json</code>, <code>corpus_labels.json</code>, <code>test_labels.json</code>,
      <code>report.md</code>, and <code>p2_provenance.json</code>. Digests (plan digest,
      rankings SHA-256) come verbatim from the recorded summary. Configure paths with
      <code>M1_APP_*</code> environment variables — no source edits.</p>

      <h2>Interface</h2>
      <p>Keyboard: <kbd>Alt</kbd>-free navigation via the sidebar; in the explorer,
      <strong>◀ / ▶</strong> step through queries when no dialog is open;
      <kbd>Esc</kbd> closes any dialog. Works in Brave and other modern browsers on Windows.</p>
    </div>`;
}

/* ------------------------------------------------------------------- boot */
function showDemoBanner() {
  const banner = $("#demo-banner");
  banner.hidden = false;
  banner.className = "demo-banner";
  banner.textContent = "Synthetic demo dataset — records, rankings, and metrics on this "
    + "instance are generated fixtures for interface testing, not the real experiment.";
}

(async function boot() {
  try {
    const health = await api("/api/health");
    if (health.demo) showDemoBanner();
  } catch (_err) { /* views render their own error states */ }
  if (!location.hash) history.replaceState(null, "", "#/dashboard");
  await route();
})();
