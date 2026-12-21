/* ============================================================================
   MMed-RAG — product experience
   Four destinations: Home · Explore · Research Findings · About.

   Principles:
   - progressive disclosure: plain language first, technical detail on request;
   - every number comes from the recorded artifacts via /api (never computed
     here except trivial formatting);
   - designed loading / empty / error states on every region;
   - keyboard reachable, reduced-motion aware.
   ========================================================================== */
"use strict";

/* ------------------------------------------------------------------ utils */
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const REDUCED_MOTION = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/* true when /api/health reports a synthetic demo instance — demo numbers are
   then explicitly marked so fixture values can never read as research results */
let IS_DEMO = false;

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

const fmtInt = (n) => (Number.isFinite(Number(n)) ? Number(n).toLocaleString("en-US") : "—");
const fmtScore = (s) => (Number.isFinite(Number(s)) ? Number(s).toFixed(2) : String(s ?? "—"));

async function api(path) {
  const res = await fetch(path, { headers: { Accept: "application/json" } });
  if (!res.ok) {
    let detail = `Request failed (HTTP ${res.status})`;
    try {
      const body = await res.json();
      if (body && body.detail != null) {
        detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
    } catch (_e) { /* non-JSON body */ }
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  return res.json();
}

/* --------------------------------------------- dataset facts (Stage 4)
   The dashboard payload is the single source for dataset identity, image
   layout, modality, licence and embedding presentation facts — static
   assets never state them. dashFacts() is a single-flight cache shared by
   every surface so one fetch feeds hero, stats, footer, About and zoom. */
let _dashFacts = null;
let _dashFactsP = null;
/* WP8: the spec descriptor (dataset.descriptor) cached beside the facts so
   synchronous renderers can read label meanings / split labels without
   dataset literals. Null until the dashboard lands; every reader falls
   back to the legacy dataset wording when it is absent. */
let _descriptor = null;
function dashFacts() {
  if (_dashFacts) return Promise.resolve(_dashFacts);
  if (!_dashFactsP) {
    _dashFactsP = api("/api/dashboard")
      .then((d) => {
        _dashFacts = d;
        _descriptor = (d && d.dataset && d.dataset.descriptor) || null;
        return d;
      })
      .catch((e) => { _dashFactsP = null; throw e; });
  }
  return _dashFactsP;
}

/* Display text for one stored label code: the payload's generic `label`
   meaning (WP8 API companion) wins, then the descriptor's verified
   codebook meaning, then the legacy binary wording. */
function labelTextFor(code, payloadLabel) {
  if (payloadLabel && payloadLabel.meaning != null) return payloadLabel.meaning;
  const labels = (_descriptor && _descriptor.labels) || [];
  const primary = labels[0];
  if (primary && primary.codebook && primary.codebook[String(code)] != null) {
    return primary.codebook[String(code)];
  }
  return code === 1 ? "glaucoma" : "no glaucoma";
}

/* "recorded <label> label" phrasing from the descriptor's primary label
   display name; the legacy dataset wording is the fallback. */
function recordedLabelPhrase() {
  const labels = (_descriptor && _descriptor.labels) || [];
  const display = labels[0] && labels[0].display_name;
  return display ? `recorded ${String(display).toLowerCase()} label` : "recorded glaucoma label";
}

function datasetFacts(dash) {
  const ds = (dash && dash.dataset) || {};
  const lic = ds.license || {};
  return {
    name: ds.display_name || "",
    modality: ds.modality || "",
    license: { name: lic.name || "", url: lic.url || "", terms: lic.terms || "" },
    codebook: ds.codebook_source || "",
  };
}

function imageFacts(imgBlock) {
  const img = imgBlock || {};
  const dims = img.dims || "";
  const description = img.description || "";
  return {
    dims,
    dimsUI: String(dims).replace(" x ", "×"),
    member: img.member || "",
    dtype: img.dtype || "",
    description,
    palette: /grayscale/i.test(description) ? "grayscale" : "",
  };
}

function modelFacts(dash) {
  const em = (dash && dash.embeddings) || {};
  const model = String(em.model || "");
  const m = /^(.+?)\s*\((.+)\)$/.exec(model);
  const core = m ? m[1] : model;
  const family = m ? m[2] : "";
  return { model, label: family ? `${family} ${core}` : core, precision: em.precision || "" };
}

const pluralModality = (m) => (!m ? "" : /s$/i.test(m) ? m : `${m}s`);

/* ------------------------------------------------------- designed states */
function skeleton(h = 180, extra = "") {
  return `<div class="skeleton" style="height:${h}px" ${extra} aria-hidden="true"></div>`;
}

function emptyState({ title, body, action = "" }) {
  return `
    <div class="state" role="status">
      <div class="state-icon" aria-hidden="true"></div>
      <h3>${esc(title)}</h3>
      <p>${body ? esc(body) : ""}</p>
      ${action}
    </div>`;
}

function errorState(message, retry, { title = "Something didn’t load" } = {}) {
  const id = `err-${Math.random().toString(36).slice(2, 8)}`;
  const html = `
    <div class="state state-error" id="${id}" role="alert">
      <h3>${esc(title)}</h3>
      <p>The application could not load this part of the page.</p>
      <div class="err-detail">${esc(message)}</div>
      ${retry ? `<button class="btn btn-quiet" data-retry type="button">Try again</button>` : ""}
    </div>`;
  if (retry) {
    queueMicrotask(() => {
      const node = document.getElementById(id);
      const btn = node && $("[data-retry]", node);
      if (btn) btn.addEventListener("click", retry);
    });
  }
  return html;
}

const chipSplit = (split) => {
  const s = String(split || "").toLowerCase();
  /* WP8: descriptor splits first (canonical name -> display label);
     the legacy spelling-prefix chain is the fallback. */
  const descSplits = (_descriptor && _descriptor.splits) || [];
  const hit = descSplits.find((sp) => {
    const c = String(sp.canonical || "").toLowerCase();
    return c && (s === c || s.startsWith(c) || c.startsWith(s));
  });
  if (hit) {
    return `<span class="chip chip-${String(hit.canonical).toLowerCase()}">${esc(hit.label)}</span>`;
  }
  const cls = s.startsWith("train") ? "training" : s.startsWith("valid") ? "validation" : "test";
  const label = s.startsWith("train") ? "Training" : s.startsWith("valid") ? "Validation" : "Test";
  return `<span class="chip chip-${cls}">${label}</span>`;
};

/* ----------------------------------------------- markdown (report appendix) */
function renderMd(src) {
  const lines = String(src || "").split(/\r?\n/);
  const out = [];
  let i = 0, para = [], listOpen = false, codeOpen = false, buf = [];

  const inline = (text) => {
    let s = esc(text);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, '<a href="$2" rel="noopener">$1</a>');
    return s;
  };
  const flushPara = () => { if (para.length) { out.push(`<p>${inline(para.join(" "))}</p>`); para = []; } };
  const flushList = () => { if (listOpen) { out.push("</ul>"); listOpen = false; } };

  while (i < lines.length) {
    const line = lines[i];
    if (codeOpen) {
      if (line.trimStart().startsWith("```")) { out.push(`<pre><code>${esc(buf.join("\n"))}</code></pre>`); buf = []; codeOpen = false; }
      else buf.push(line);
      i += 1; continue;
    }
    if (line.trimStart().startsWith("```")) { flushPara(); flushList(); codeOpen = true; i += 1; continue; }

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
    para.push(line.trim());
    i += 1;
  }
  if (codeOpen) out.push(`<pre><code>${esc(buf.join("\n"))}</code></pre>`);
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
  return `<dl class="kv">${rows.map(([k, v]) =>
    `<dt>${esc(k)}</dt><dd class="${String(v).length > 42 ? "mono" : ""}">${
      esc(typeof v === "object" ? JSON.stringify(v) : v)
    }</dd>`).join("")}</dl>`;
}

const CATEGORICAL_META = new Set(["gender", "race", "ethnicity", "language", "marital_status"]);

function metaSourcePhrase(dash) {
  const f = datasetFacts(dash);
  if (f.codebook) {
    return f.name ? `${f.name} data dictionary (${f.codebook})` : `data dictionary (${f.codebook})`;
  }
  return f.name ? `${f.name} data dictionary` : "data dictionary";
}

/* fill every legend source token inside `rootEl` from the cached dashboard
   (or fetch it once) — the generic phrase stays if the API is unreachable */
function fillMetaSource(rootEl) {
  const paint = (dash) => {
    $$("[data-meta-source]", rootEl).forEach((el) => { el.textContent = metaSourcePhrase(dash); });
  };
  if (_dashFacts) paint(_dashFacts);
  else dashFacts().then(paint).catch(() => { /* generic phrase stays */ });
}

function metaTable(meta) {
  const names = {
    age: "Age", gender: "Gender", race: "Race", ethnicity: "Ethnicity",
    language: "Language", marital_status: "Marital status",
  };
  const rows = Object.entries(meta || {}).map(([k, v]) => {
    let cell;
    if (v === null || v === undefined) {
      /* field absent from this record — distinct from a decode failure */
      cell = `<span class="meta-missing">not recorded</span>`;
    } else if (typeof v === "object") {
      /* present but undecodable/invalid — the reason travels with it */
      cell = `<span class="meta-error">could not be decoded — ${esc(v.error || "unknown error")}</span>`;
    } else if (CATEGORICAL_META.has(k) && typeof v === "number") {
      /* an integer category code with no verified meaning — never invented */
      cell = `<span class="meta-code">code ${esc(v)}</span>`
        + ` <span class="meta-code-note">— meaning not documented</span>`;
    } else {
      cell = esc(String(v));
    }
    return `<dt>${esc(names[k] || k)}</dt><dd>${cell}</dd>`;
  }).join("");
  return `<dl class="kv">${rows}</dl>
    <p class="faint meta-legend">Category names are translated from the official
      <span data-meta-source>data dictionary</span>;
      codes without a documented meaning are shown as raw codes. Age is validated
      as a number — never blindly coerced.</p>`;
}

/* ------------------------------------------------------------------ modal */
let modalCleanup = null;

function openModal(inner, { wide = false, label = "Detail" } = {}) {
  closeModal();
  const root = $("#modal-root");
  const lastFocus = document.activeElement;
  root.innerHTML = `
    <div class="modal-backdrop">
      <div class="modal${wide ? " modal-wide" : ""}" role="dialog" aria-modal="true" aria-label="${esc(label)}">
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

function openZoom(url, caption, dash) {
  const im = imageFacts(dash && dash.dataset && dash.dataset.image);
  const sub = im.dims
    ? `<p class="modal-sub">${esc(String(im.dims).replace(" x ", " × "))}${im.palette ? ` ${esc(im.palette)}` : ""} photograph, exactly as stored.</p>`
    : "";
  openModal(`
    <div class="modal-kicker">Full-size image</div>
    <h2>${esc(caption)}</h2>
    ${sub}
    <div class="modal-zoom"><img src="${esc(url)}" alt="${esc(caption)}"></div>
  `, { wide: true, label: `Image: ${caption}` });
}

/* ---------------------------------------------------------------- router */
const views = {
  home: renderHome,
  explore: renderExplore,
  findings: renderFindings,
  about: renderAbout,
};

/* older bookmarks keep working */
const LEGACY = { dashboard: "home", explorer: "explore", evaluation: "findings", dataset: "explore" };

function currentView() {
  let name = location.hash.replace(/^#\/?/, "");
  if (LEGACY[name]) {
    history.replaceState(null, "", `#/${LEGACY[name]}`);
    name = LEGACY[name];
  }
  return views[name] ? name : "home";
}

let navTriggered = false;

async function route() {
  const name = currentView();
  closeModal();
  $$("[data-nav]").forEach((a) => {
    if (a.dataset.nav === name) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current", "page");
  });
  const root = $("#view-root");
  root.innerHTML = `<div style="padding: clamp(40px,8vh,90px) var(--page-x)">${skeleton(240)}</div>`;
  try {
    await views[name](root);
  } catch (err) {
    root.innerHTML = `<div style="padding: clamp(40px,8vh,90px) var(--page-x)">${
      errorState(err.message || String(err), () => route(), { title: "This page could not load" })
    }</div>`;
  }
  if (navTriggered) {
    navTriggered = false;
    window.scrollTo({ top: 0, behavior: "auto" });
    $("#main").focus({ preventScroll: true });
  }
}

window.addEventListener("hashchange", () => { navTriggered = true; route(); });

/* ============================================================== HOME ===== */
async function renderHome(root) {
  root.innerHTML = `
    <section class="hero">
      <div class="hero-copy">
        <span class="eyebrow">MMed-RAG · Medical image retrieval research</span>
        <h1 class="display">Find the eyes that <em>look alike</em>.</h1>
        <p class="hero-sub">
          MMed-RAG is a research project about searching a large library of retinal
          photographs. Choose an image, see the ones a frozen model finds visually
          similar — and read exactly what the completed experiments did, and did not, show.
        </p>
        <div class="hero-actions">
          <a class="btn btn-primary" href="#/explore">Explore Eye Images</a>
          <a class="link-arrow" href="#/findings">Read the research findings →</a>
        </div>
        <p class="hero-note" id="hero-note"></p>
      </div>
      <div class="hero-visual is-empty" id="hero-visual" aria-hidden="false">
        <div class="hero-rings"></div>
        <div class="hero-eye" id="hero-eye"></div>
        <svg class="sat-link" id="sat-links" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"></svg>
        <div id="satellites"></div>
      </div>
    </section>

    <section class="stat-strip" id="home-stats" aria-label="Dataset overview">
      ${[1, 2, 3, 4].map(() => `<div class="stat"><div class="skeleton" style="height:64px" aria-hidden="true"></div></div>`).join("")}
    </section>

    <section class="section">
      <div class="section-head">
        <span class="section-index">01</span>
        <div>
          <h2 class="section-title">How it works</h2>
          <p class="section-sub">Three steps, no jargon required.</p>
        </div>
      </div>
      <div class="how-grid">
        <div class="how-step">
          <span class="step-idx">STEP 01</span>
          <h3>Pick an image</h3>
          <p>Start with any photograph from the held-out set — images the research kept
             aside specifically for testing.</p>
        </div>
        <div class="how-step">
          <span class="step-idx">STEP 02</span>
          <h3>See what looks alike</h3>
          <p>The system searches a library of training images by visual resemblance and
             shows the five closest matches, exactly as recorded during the study.</p>
        </div>
        <div class="how-step">
          <span class="step-idx">STEP 03</span>
          <h3>Read what the research showed</h3>
          <p>Two completed experiments measured how useful this similarity search really
             is — reported honestly, with their limits stated.</p>
        </div>
      </div>
    </section>

    <section class="section">
      <div class="section-head">
        <span class="section-index">02</span>
        <div>
          <h2 class="section-title">A glimpse from the library</h2>
          <p class="section-sub">Real retinal photographs from the held-out set.</p>
        </div>
        <a class="link-arrow" href="#/explore" style="margin-left:auto">Open the explorer →</a>
      </div>
      <div class="preview-strip" id="home-strip">${skeleton(90)}</div>
    </section>`;

  /* dataset overview + hero + strip load independently so one failure
     never blanks the whole first impression */
  loadHomeStats();
  loadHero();
  loadHeroNote();
}

async function loadHomeStats() {
  const host = $("#home-stats");
  if (!host) return;
  try {
    const dash = await dashFacts();
    const c = dash.counts || {};
    const total = c.records ?? dash.dataset?.records_total;
    const train = c.Training ?? dash.dataset?.splits?.Training;
    const test = c.Test ?? dash.dataset?.splits?.Test;
    const im = imageFacts(dash.dataset && dash.dataset.image);
    if (!host.isConnected) return;
    host.innerHTML = `
      <div class="stat"><div class="stat-num">${fmtInt(total)}<span class="stat-unit">images</span></div>
        <div class="stat-label">In the dataset</div></div>
      <div class="stat"><div class="stat-num">${fmtInt(train)}<span class="stat-unit">images</span></div>
        <div class="stat-label">Training library</div></div>
      <div class="stat"><div class="stat-num">${fmtInt(test)}<span class="stat-unit">images</span></div>
        <div class="stat-label">Held out for testing</div></div>
      <div class="stat"><div class="stat-num">${im.dimsUI ? esc(im.dimsUI) : "—"}</div>
        <div class="stat-label">Pixels · ${esc(im.palette || "image")}</div></div>`;
  } catch (err) {
    if (host.isConnected) {
      host.innerHTML = `<div class="stat" style="grid-column:1/-1">${
        errorState(err.message, loadHomeStats, { title: "Dataset overview unavailable" })
      }</div>`;
    }
  }
}

async function loadHero() {
  const eyeHost = $("#hero-eye");
  if (!eyeHost) return;
  try {
    const list = await api("/api/queries?limit=8");
    const first = (list.items || [])[0];
    if (!first) {
      eyeHost.innerHTML = emptyState({ title: "No images available", body: "The dataset could not be read in this installation." });
      return;
    }
    eyeHost.innerHTML = `<img src="/api/images/${first.row}?size=full" alt="Retinal photograph from the held-out set">`;
    const visual = $("#hero-visual");
    if (visual) visual.classList.remove("is-empty");

    /* strip */
    const strip = $("#home-strip");
    if (strip && strip.isConnected) {
      strip.innerHTML = list.items.slice(0, 8).map((it) => `
        <a href="#/explore" data-row="${it.row}" aria-label="Open ${esc(it.filename)} in the explorer">
          <img src="${esc(it.thumb_url)}" alt="" loading="lazy">
        </a>`).join("");
      $$("a[data-row]", strip).forEach((a) => a.addEventListener("click", () => {
        ex.focusRow = Number(a.dataset.row);
        ex.search = "";
      }));
    }

    /* satellites = the recorded five most similar images */
    try {
      const ranking = await api(`/api/queries/${first.row}/ranking?k=5`);
      renderSatellites(first, ranking.neighbors || []);
    } catch (_e) {
      /* no ranking recorded — the ring alone still reads well */
    }
  } catch (err) {
    eyeHost.innerHTML = errorState(err.message, loadHero, { title: "Hero image unavailable" });
  }
}

function renderSatellites(query, neighbors) {
  const host = $("#satellites");
  const links = $("#sat-links");
  if (!host || !neighbors.length) return;
  const angles = [-65, -32, 0, 32, 65];
  const radius = 41;
  const pos = angles.map((deg) => {
    const r = (deg * Math.PI) / 180;
    return { x: 50 + radius * Math.cos(r), y: 50 - radius * Math.sin(r) };
  });
  if (links) {
    links.innerHTML = pos.map((p) =>
      `<line x1="50" y1="50" x2="${p.x.toFixed(1)}" y2="${p.y.toFixed(1)}"/>`).join("");
  }
  host.innerHTML = neighbors.slice(0, 5).map((n, i) => `
    <button class="satellite" type="button" data-row="${n.id}"
      style="left:${pos[i].x}%; top:${pos[i].y}%"
      title="Open the explorer · similar image ${i + 1}"
      aria-label="Open similar image ${i + 1}, ${esc(n.filename)}, in the explorer">
      <img src="${esc(n.thumb_url)}" alt="" loading="lazy">
      <span class="sat-idx">0${i + 1}</span>
    </button>`).join("");
  $$(".satellite", host).forEach((btn) => btn.addEventListener("click", () => {
    ex.focusRow = Number(btn.dataset.row);
    ex.search = "";
    location.hash = "#/explore";
  }));
}

/* =========================================================== EXPLORE ===== */
const ex = {
  mode: "heldout",          // heldout | all
  search: "",
  pageSize: 48,
  items: [],
  total: 0,
  selected: null,           // list item
  detail: null,             // /api/records/{row}
  ranking: null,            // /api/queries/{row}/ranking | null (no ranking)
  focusRow: null,           // preselect requested from elsewhere
  listAbort: null,
  selAbort: null,
};

const exListPath = () => ex.mode === "heldout"
  ? `/api/queries?search=${encodeURIComponent(ex.search)}&offset=0&limit=${ex.pageSize}`
  : `/api/dataset?split=&search=${encodeURIComponent(ex.search)}&offset=0&limit=${ex.pageSize}`;

async function renderExplore(root) {
  root.innerHTML = `
    <header class="page-head">
      <span class="eyebrow">Explore</span>
      <h1 class="page-title">Choose an image.<br>See what looks alike.</h1>
      <p class="page-deck">
        Start with any image from the held-out test set. The frozen model shows the
        five most similar images from the research library — results exactly as they
        were recorded, never recomputed.
      </p>
    </header>

    <div class="explore-toolbar">
      <div class="segmented" role="group" aria-label="Choose which images to browse">
        <button type="button" data-mode="heldout" aria-pressed="${ex.mode === "heldout"}">Held-out images</button>
        <button type="button" data-mode="all" aria-pressed="${ex.mode === "all"}">Entire dataset</button>
      </div>
      <input class="field" id="ex-search" type="search" placeholder="Search by file name…"
             value="${esc(ex.search)}" autocomplete="off" aria-label="Search images by file name">
      <span class="explore-count" id="ex-count" aria-live="polite"></span>
    </div>

    <div class="sheet-wrap">
      <div id="ex-sheet" aria-label="Image browser">${skeleton(220)}</div>
      <div class="sheet-more" id="ex-more"></div>
    </div>

    <div class="explore-stage" id="ex-stage">
      <section aria-label="Selected image">
        <div class="stage-label"><span class="num">2</span><h2>Your image</h2></div>
        <div id="ex-viewer">${skeleton(300)}</div>
      </section>
      <section class="similar-panel" aria-label="Similar images">
        <div class="stage-label"><span class="num">3</span><h2>Visually similar images</h2></div>
        <p class="similar-intro">
          Retrieved because their frozen embeddings are the <strong>nearest neighbours</strong>
          of your image in the training library — the five closest by cosine similarity,
          recorded once at evaluation time and never recomputed. Each card shows the
          similarity score, the stored research label where one exists, and whether that
          label agrees with your image's.
        </p>
        <div id="ex-similar">${skeleton(300)}</div>
        <div class="callout">
          <strong>What this comparison shows — and what it cannot</strong>
          <p>When a match carries the same stored label as your image, the frozen
             similarity signal has grouped two like-labelled images — exactly the pattern
             the Research Findings page measures across the whole test set. It cannot
             establish that either image’s owner has any condition: these are research
             annotations attached to images, not diagnoses, and one agreement on its own
             proves nothing. Similarity is resemblance, never a diagnosis.</p>
        </div>
      </section>
    </div>`;

  $$("[data-mode]", root).forEach((btn) => btn.addEventListener("click", () => {
    if (ex.mode === btn.dataset.mode) return;
    ex.mode = btn.dataset.mode;
    $$("[data-mode]", root).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === ex.mode)));
    exLoad(true);
  }));

  let debounce = null;
  $("#ex-search").addEventListener("input", (ev) => {
    clearTimeout(debounce);
    debounce = setTimeout(() => {
      ex.search = ev.target.value.trim();
      exLoad(true);
    }, 300);
  });

  if (ex.items.length && !ex.focusRow) {
    paintSheet();
    if (ex.selected) showSelection(ex.selected.row);
    else exLoad(true);
  } else {
    await exLoad(true);
  }
}

async function exLoad(reset) {
  if (ex.listAbort) ex.listAbort.abort();
  const ctrl = new AbortController();
  ex.listAbort = ctrl;
  const sheet = $("#ex-sheet");
  if (!sheet) return;
  if (reset) {
    sheet.innerHTML = skeleton(220);
    $("#ex-more").innerHTML = "";
  }
  try {
    const list = await api(exListPath());
    if (ctrl.signal.aborted) return;
    ex.total = list.total;
    ex.items = list.items || [];
    paintSheet();
    paintCount();

    const focus = ex.focusRow;
    ex.focusRow = null;
    if (focus != null) {
      let hit = ex.items.find((it) => it.row === focus);
      if (!hit && ex.mode === "heldout") {
        /* this image lives in the training library — browse the whole dataset
           so the selected image is visible in the sheet */
        ex.mode = "all";
        $$("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === "all")));
        ex.focusRow = focus;
        return exLoad(true);
      }
      showSelection(focus, hit || null);
    } else if (reset && ex.items.length) {
      showSelection(ex.items[0].row, ex.items[0]);
    } else if (!ex.items.length) {
      ex.selected = null; ex.detail = null; ex.ranking = null;
      paintViewer(); paintSimilar();
    }
  } catch (err) {
    if (ctrl.signal.aborted || err.name === "AbortError") return;
    sheet.innerHTML = errorState(err.message, () => exLoad(reset), { title: "The image browser could not load" });
  }
}

function paintCount() {
  const el = $("#ex-count");
  if (!el) return;
  if (!ex.total) { el.textContent = "No images"; return; }
  el.textContent = `${fmtInt(ex.items.length)} of ${fmtInt(ex.total)} shown`;
}

function paintSheet() {
  const sheet = $("#ex-sheet");
  if (!sheet) return;
  if (!ex.items.length) {
    sheet.innerHTML = emptyState({
      title: ex.search ? "No matches" : "No images here",
      body: ex.search
        ? `Nothing in this collection matches “${ex.search}”.`
        : "This collection is empty in the current installation.",
    });
    $("#ex-more").innerHTML = "";
    return;
  }
  sheet.innerHTML = `<div class="sheet">${ex.items.map((it, i) => `
    <button class="sheet-cell" type="button" data-row="${it.row}"
      aria-pressed="${ex.selected && ex.selected.row === it.row}"
      aria-label="Select image ${esc(it.filename)}">
      <img src="${esc(it.thumb_url)}" alt="" loading="lazy">
      <span class="cell-idx">${String(i + 1).padStart(2, "0")}</span>
    </button>`).join("")}</div>`;

  $$(".sheet-cell", sheet).forEach((cell) =>
    cell.addEventListener("click", () => showSelection(Number(cell.dataset.row))));

  const more = $("#ex-more");
  if (ex.items.length < ex.total) {
    more.innerHTML = `<button class="btn btn-quiet" id="ex-showmore" type="button">Show more images</button>`;
    $("#ex-showmore").addEventListener("click", exLoadMore);
  } else {
    more.innerHTML = "";
  }
}

async function exLoadMore() {
  const btn = $("#ex-showmore");
  if (btn) { btn.disabled = true; btn.textContent = "Loading…"; }
  try {
    const offset = ex.items.length;
    const path = ex.mode === "heldout"
      ? `/api/queries?search=${encodeURIComponent(ex.search)}&offset=${offset}&limit=${ex.pageSize}`
      : `/api/dataset?split=&search=${encodeURIComponent(ex.search)}&offset=${offset}&limit=${ex.pageSize}`;
    const list = await api(path);
    ex.items = ex.items.concat(list.items || []);
    paintSheet();
    paintCount();
  } catch (err) {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Show more images";
      btn.title = err.message;
    }
  }
}

async function showSelection(row, item = null) {
  ex.selected = item || (ex.selected && ex.selected.row === row ? ex.selected : { row, filename: `image #${row}`, thumb_url: `/api/images/${row}?size=thumb`, split: item ? item.split : "" });
  ex.detail = null;
  ex.ranking = undefined; // undefined = loading, null = none recorded
  ex.selError = null;
  ex.rankingError = null;

  $$(".sheet-cell").forEach((c) =>
    c.setAttribute("aria-pressed", String(Number(c.dataset.row) === row)));

  paintViewer();
  paintSimilar();

  if (ex.selAbort) ex.selAbort.abort();
  const ctrl = new AbortController();
  ex.selAbort = ctrl;

  try {
    /* meta=1: the stored research label (for agreement with matches) and the
       demographic fields — the latter are rendered only inside the disclosure */
    const detail = await api(`/api/records/${row}?meta=1`);
    if (ctrl.signal.aborted) return;
    ex.detail = detail;
    ex.selected = { ...ex.selected, ...detail };
    paintViewer();
  } catch (err) {
    if (ctrl.signal.aborted) return;
    ex.detail = { error: err.message };
    ex.selError = err.message;
    ex.ranking = null;
    paintViewer();
    paintSimilar();
    return;
  }

  try {
    const ranking = await api(`/api/queries/${row}/ranking?k=5`);
    if (ctrl.signal.aborted) return;
    ex.ranking = ranking;
  } catch (err) {
    if (ctrl.signal.aborted) return;
    ex.ranking = null; // 404 → no recorded ranking; anything else → an error state
    if (err.status !== 404) ex.rankingError = err.message;
  }
  paintSimilar();
}

function paintViewer() {
  const host = $("#ex-viewer");
  if (!host) return;
  if (!ex.selected) {
    host.innerHTML = emptyState({ title: "Choose an image", body: "Pick any image from the sheet above to begin." });
    return;
  }
  if (ex.detail && ex.detail.error) {
    host.innerHTML = errorState(ex.detail.error, () => showSelection(ex.selected.row, ex.selected), { title: "This image could not be opened" });
    return;
  }
  if (!ex.detail) {
    host.innerHTML = skeleton(300);
    return;
  }
  const d = ex.detail;
  const testBadge = d.is_test_query ? `<span class="chip chip-accent">Held-out test image</span>` : "";
  const labelChip = d.glaucoma_label != null
    ? `<span class="chip ${d.glaucoma_label === 1 ? "chip-accent" : ""}" title="Stored research label on this record — not a diagnosis">stored label: ${esc(labelTextFor(d.glaucoma_label, d.label))}</span>`
    : "";
  host.innerHTML = `
    <div class="frame">
      <div class="frame-img" id="ex-zoom" role="button" tabindex="0"
           aria-label="View ${esc(d.filename)} full size">
        <img src="${esc(d.image_url)}" alt="Retinal photograph ${esc(d.filename)}">
      </div>
      <div class="frame-meta">
        <span class="filename">${esc(d.filename)}</span>
        ${chipSplit(d.split)}
        ${testBadge}
        ${labelChip}
        <span class="meta-spacer"></span>
        <button class="btn btn-quiet btn-sm" type="button" id="ex-zoom-btn">Zoom</button>
      </div>
      <span class="corner-b" aria-hidden="true"></span>
    </div>

    <details class="disclose">
      <summary>More information</summary>
      <div class="disclose-body" id="ex-more-info"></div>
    </details>

    <details class="disclose">
      <summary>Technical details</summary>
      <div class="disclose-body">
        ${kvTable([
          ["Row in dataset", d.row],
          ["Split (internal)", d.split],
          ["Image endpoint", d.image_url],
          ["Similarity search", d.is_test_query ? "recorded for this image" : "only recorded for held-out test images"],
        ])}
      </div>
    </details>`;

  const zoom = () => {
    dashFacts().catch(() => null).then((dash) => openZoom(d.image_url, d.filename, dash));
  };
  $("#ex-zoom").addEventListener("click", zoom);
  $("#ex-zoom").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); zoom(); }
  });
  $("#ex-zoom-btn").addEventListener("click", zoom);

  /* progressive disclosure: demographics render only when this section is
     opened — they are never part of the main view (fetched once with the
     record so opening is instant) */
  const moreDetails = $$(".disclose", host)[0];
  if (moreDetails) {
    moreDetails.addEventListener("toggle", () => {
      if (!moreDetails.open) return;
      const body = $("#ex-more-info");
      if (body.dataset.loaded) return;
      body.dataset.loaded = "1";
      body.innerHTML = `
        ${d.metadata ? metaTable(d.metadata) : `<p class="muted" style="margin-top:0">No demographic fields recorded for this image.</p>`}
        <p class="faint" style="font-size:12.5px;margin-bottom:0">
          Demographic fields are sensitive: they appear only in this section and
          never in the main view. The stored label shown above is
          <strong>the dataset’s ${esc(recordedLabelPhrase())}</strong> — an annotation
          carried in the dataset’s label files for research evaluation, not a
          clinical diagnosis of any person.</p>`;
      fillMetaSource(body);
    });
  }
}

function paintSimilar() {
  const host = $("#ex-similar");
  if (!host) return;
  if (!ex.selected) {
    host.innerHTML = emptyState({ title: "Nothing to compare yet", body: "Select an image to see its nearest matches." });
    return;
  }
  if (ex.ranking === undefined) { host.innerHTML = skeleton(300); return; }
  if (ex.selError || ex.rankingError) {
    host.innerHTML = errorState(
      ex.selError || ex.rankingError,
      () => showSelection(ex.selected.row, ex.selected),
      { title: "Similar images could not be loaded" },
    );
    return;
  }

  if (ex.ranking === null) {
    const isTest = ex.detail && ex.detail.is_test_query;
    host.innerHTML = emptyState({
      title: isTest ? "No recorded matches" : "Its neighbours were never recorded",
      body: isTest
        ? "The frozen run did not record neighbours for this particular image."
        : "Similarity matches exist only for the held-out test images — this one is part "
          + "of the training library that other images match against.",
      action: isTest ? "" : `<button class="btn btn-quiet" id="ex-switch-heldout" type="button">Show held-out images</button>`,
    });
    const sw = $("#ex-switch-heldout");
    if (sw) sw.addEventListener("click", () => {
      ex.mode = "heldout";
      $$("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === "heldout")));
      exLoad(true);
    });
    return;
  }

  const neighbors = ex.ranking.neighbors || [];
  if (!neighbors.length) {
    host.innerHTML = emptyState({ title: "No matches recorded", body: "This image has no neighbours in the frozen results." });
    return;
  }
  const queryLabel = ex.detail && ex.detail.glaucoma_label != null
    ? ex.detail.glaucoma_label : null;
  const labelText = (v, p) => labelTextFor(v, p);

  host.innerHTML = `<div class="sim-grid">${neighbors.map((n) => {
    const nLabel = n.glaucoma_label != null ? n.glaucoma_label : null;
    let labelLine = "";
    if (nLabel != null && queryLabel != null) {
      const agrees = nLabel === queryLabel;
      labelLine = `
        <span class="sim-labels">
          <span class="tag-recorded">recorded: ${esc(labelText(nLabel, n.label))}</span>
          <span class="tag-agree ${agrees ? "agree" : "differ"}">${
            agrees ? "agrees with your image" : "differs from your image"}</span>
        </span>`;
    } else if (nLabel != null) {
      labelLine = `<span class="sim-labels"><span class="tag-recorded">recorded: ${esc(labelText(nLabel, n.label))}</span></span>`;
    }
    return `
    <button class="sim-card" type="button" data-row="${n.id}"
      aria-label="Open match ${n.rank}: ${esc(n.filename)}${nLabel != null ? `, recorded ${esc(labelText(nLabel, n.label))}` : ""}">
      <span class="sim-img"><img src="${esc(n.thumb_url)}" alt="" loading="lazy"></span>
      <span class="sim-body">
        <span class="sim-rank">Match ${String(n.rank).padStart(2, "0")}
          <span class="sim-score">similarity ${fmtScore(n.score)}</span></span>
        <span class="sim-score-bar" aria-hidden="true"><i style="width:${Math.max(2, Math.min(100, Number(n.score) * 100)).toFixed(1)}%"></i></span>
        <span class="sim-name">${esc(n.filename)}</span>
        ${labelLine}
      </span>
    </button>`;
  }).join("")}</div>`;

  $$(".sim-card", host).forEach((card) =>
    card.addEventListener("click", () => openMatch(Number(card.dataset.row))));
}

async function openMatch(row) {
  const n = (ex.ranking && ex.ranking.neighbors || []).find((x) => x.id === row);
  const queryName = ex.selected ? (ex.selected.filename || "") : "";
  const queryLabel = ex.detail && ex.detail.glaucoma_label != null
    ? ex.detail.glaucoma_label : null;
  const nLabel = n && n.glaucoma_label != null ? n.glaucoma_label : null;
  const labelText = (v, p) => labelTextFor(v, p);
  let agreementChip = "";
  if (nLabel != null && queryLabel != null) {
    const agrees = nLabel === queryLabel;
    agreementChip = `<span class="chip ${agrees ? "chip-ok" : ""}">label ${
      agrees ? "agrees" : "differs"} with your image</span>`;
  }
  openModal(`
    <div class="modal-kicker">Similar image${n ? ` · match ${String(n.rank).padStart(2, "0")}` : ""}</div>
    <h2>${esc(n ? n.filename : `Record #${row}`)}</h2>
    <p class="modal-sub">
      ${n ? chipSplit(n.split) : ""}
      ${n ? `<span class="muted">visual similarity ${fmtScore(n.score)} to ${esc(queryName)}</span>` : ""}
      ${nLabel != null ? `<span class="chip ${nLabel === 1 ? "chip-accent" : ""}">stored label: ${esc(labelText(nLabel, n.label))}</span>` : ""}
      ${agreementChip}
    </p>
    <div class="modal-zoom"><img src="/api/images/${row}?size=full" alt="Retinal photograph ${esc(n ? n.filename : `record ${row}`)}"></div>
    <div class="callout callout-calm" style="margin-top:16px">
      <strong>Why this image was retrieved</strong>
      <p>${n ? `Its frozen embedding is among the five closest to ${esc(queryName)} in the
         training library (cosine similarity, rank ${n.rank}, recorded once at evaluation
         time — never recomputed).` : "It appeared in the recorded ranking for this image."}
         ${nLabel != null ? `The stored label above is a research annotation used to measure
         the experiment afterwards — not a diagnosis, and not what selected this match.` : ""}</p>
    </div>

    <details class="disclose">
      <summary>More information</summary>
      <div class="disclose-body" id="om-info"><p class="muted" style="margin-top:0">Loading…</p></div>
    </details>
    <details class="disclose">
      <summary>Technical details</summary>
      <div class="disclose-body">
        ${kvTable([
          ["Library row", row],
          ["Similarity (full precision)", n ? n.score_text : "—"],
          ["Source", "frozen rankings.jsonl"],
        ])}
      </div>
    </details>
    <div class="modal-actions">
      <button class="btn btn-quiet" type="button" id="om-close">Close</button>
    </div>
  `, { wide: true, label: `Similar image ${n ? n.filename : row}` });

  const extra = $("#om-close");
  if (extra) extra.addEventListener("click", closeModal);

  const details = $$("#modal-root .disclose")[0];
  if (details) {
    details.addEventListener("toggle", async () => {
      if (!details.open) return;
      const body = $("#om-info");
      if (!body || body.dataset.loaded) return;
      body.dataset.loaded = "1";
      try {
        const full = await api(`/api/records/${row}?meta=1`);
        body.innerHTML = `${metaTable(full.metadata)}
          ${full.glaucoma_label != null ? `
            <div class="callout callout-calm" style="margin-top:16px">
              <strong>Dataset’s recorded label</strong>
              <p>This training record carries the dataset’s ${esc(recordedLabelPhrase())}
                 (${full.label && full.label.meaning != null ? esc(full.label.meaning) : full.glaucoma_label}) — a research annotation used only to measure
                 the experiment afterwards. It is not a clinical diagnosis, and it
                 played no part in picking this match.</p>
            </div>` : ""}`;
        fillMetaSource(body);
      } catch (err) {
        body.dataset.loaded = "";
        body.innerHTML = errorState(err.message, () => details.dispatchEvent(new Event("toggle")));
      }
    });
  }
}

/* ========================================================== FINDINGS ===== */
async function renderFindings(root) {
  root.innerHTML = `
    <header class="page-head">
      <span class="eyebrow">Research findings</span>
      <h1 class="page-title">What we tested —<br>and what it means.</h1>
      <p class="page-deck">
        This page reports the completed experiments in plain language, using only
        recorded results. Nothing here is recomputed, reinterpreted, or overstated.
      </p>
    </header>

    <section class="section">
      <div class="section-head">
        <span class="section-index">01</span>
        <div>
          <h2 class="section-title">The question</h2>
          <p class="section-sub">Why similarity search, and what we asked of it.</p>
        </div>
      </div>
      <div class="prose" style="padding:0;max-width:74ch">
        <p>Labels for medical images are expensive; visual similarity is cheap. If a
        system can surface the images that look most like the one in front of you, the
        neighbours might carry useful signal. We tested that idea with a
        <strong>frozen</strong> system — a pretrained model that was never fine-tuned,
        searching a fixed library, with results recorded once.</p>
        <ul>
          <li><strong>P1 · Image → text:</strong> can an image retrieve its own written
              description from a library of reports?</li>
          <li><strong>P2 · Glaucoma similarity:</strong> does the similarity score rank
              images by their recorded glaucoma label better than chance?</li>
        </ul>
        <p class="muted">Below, P2 is reported in full. P1 appears in the technical
        appendix when a recorded report exists in this installation.</p>
      </div>
    </section>

    <section class="section">
      <div class="section-head">
        <span class="section-index">02</span>
        <div>
          <h2 class="section-title">How the experiment worked</h2>
          <p class="section-sub">The P2 evaluation, in four steps.</p>
        </div>
      </div>
      <div class="finding-flow" id="find-flow">${skeleton(150)}</div>
      <div class="callout callout-calm" style="margin-top:24px">
        <strong>Why this is fair</strong>
        <p>The model never sees a single label while searching — labels are read only
           afterwards, to measure how well the frozen scores separate them.</p>
      </div>
      <div id="find-labels" style="margin-top:34px">${skeleton(120)}</div>
    </section>

    <section class="section">
      <div class="section-head">
        <span class="section-index">03</span>
        <div>
          <h2 class="section-title">What we found</h2>
          <p class="section-sub">The recorded result of the P2 evaluation.</p>
        </div>
      </div>
      <div id="find-result">${skeleton(260)}</div>
    </section>

    <section class="section">
      <div class="section-head">
        <span class="section-index">04</span>
        <div>
          <h2 class="section-title">What it does not mean</h2>
          <p class="section-sub">Stated plainly, because it matters.</p>
        </div>
      </div>
      <div id="find-limits">${skeleton(160)}</div>
    </section>

    <section class="section">
      <div class="section-head">
        <span class="section-index">05</span>
        <div>
          <h2 class="section-title">Experiment status</h2>
          <p class="section-sub">Completed work versus work that was deliberately not done.</p>
        </div>
      </div>
      <div id="find-status">${skeleton(220)}</div>
    </section>

    <section class="section tech-block">
      <div class="section-head">
        <span class="section-index">06</span>
        <div>
          <h2 class="section-title">Technical appendix</h2>
          <p class="section-sub">Recorded reports, provenance and verification — for those who want to inspect them.</p>
        </div>
      </div>
      <div id="find-tech">${skeleton(160)}</div>
    </section>`;

  loadFlow();
  loadLabels();
  loadResult();
  loadLimits();
  loadStatus();
  loadTech();
}

async function loadFlow() {
  const host = $("#find-flow");
  if (!host) return;
  try {
    const stats = await api("/api/dataset/stats");
    const test = stats.splits?.Test;
    const train = stats.splits?.Training;
    if (!host.isConnected) return;
    host.innerHTML = `
      <div class="flow-step">
        <span class="flow-idx">STEP 01</span>
        <h3>Embed the test image</h3>
        <p>One of ${fmtInt(test)} held-out photographs is turned into a numeric
           fingerprint by a pretrained model — once, offline.</p>
      </div>
      <div class="flow-step">
        <span class="flow-idx">STEP 02</span>
        <h3>Search the library</h3>
        <p>Its nearest neighbours are found among ${fmtInt(train)} training images by
           cosine similarity. The results were frozen at evaluation time.</p>
      </div>
      <div class="flow-step">
        <span class="flow-idx">STEP 03</span>
        <h3>Score the neighbours</h3>
        <p>The score is the share of the five nearest neighbours that carry the
           glaucoma label — a number between 0 and 1.</p>
      </div>
      <div class="flow-step">
        <span class="flow-idx">STEP 04</span>
        <h3>Measure the ranking</h3>
        <p>All ${fmtInt(test)} scores are ranked against the recorded labels,
           producing one AUROC value for the whole experiment.</p>
      </div>`;
  } catch (err) {
    if (host.isConnected) host.innerHTML = errorState(err.message, loadFlow, { title: "Experiment diagram unavailable" });
  }
}

async function loadLabels() {
  const host = $("#find-labels");
  if (!host) return;
  try {
    const stats = await api("/api/dataset/stats");
    const dist = stats.label_distribution;
    if (!host.isConnected) return;
    if (!dist || !dist.Training) {
      host.innerHTML = "";
      return;
    }
    const rows = [];
    for (const [split, d] of Object.entries(dist)) {
      if (!d || d.note || d.label_0 == null) continue;
      const total = (d.label_0 + d.label_1) || 1;
      rows.push(`
        <div class="bar-row">
          <span class="bar-label">${esc(split)} · no glaucoma label</span>
          <span class="bar alt"><i style="width:${((d.label_0 / total) * 100).toFixed(1)}%"></i></span>
          <span class="bar-val">${fmtInt(d.label_0)}</span>
        </div>
        <div class="bar-row">
          <span class="bar-label">${esc(split)} · glaucoma label</span>
          <span class="bar"><i style="width:${((d.label_1 / total) * 100).toFixed(1)}%"></i></span>
          <span class="bar-val">${fmtInt(d.label_1)}</span>
        </div>`);
    }
    host.innerHTML = `
      <h3 style="font-family:var(--serif);font-weight:500;font-size:1.15rem;margin:0 0 6px">
        The labels used for measurement</h3>
      <p class="muted" style="font-size:14.5px;max-width:60ch;margin:0 0 18px">
        Roughly balanced classes in every labelled split — so a score of 0.5 really does
        mean chance. Labels come from the recorded dataset and are used only for
        evaluation, never for searching.</p>
      <div class="bars">${rows.join("")}</div>`;
  } catch (err) {
    if (host.isConnected) host.innerHTML = errorState(err.message, loadLabels, { title: "Label context unavailable" });
  }
}

async function loadResult() {
  const host = $("#find-result");
  if (!host) return;
  try {
    const ev = await api("/api/evaluation");
    const p2 = ev.p2 || {};
    if (!host.isConnected) return;
    if (!p2.present) {
      host.innerHTML = emptyState({
        title: "No recorded evaluation found",
        body: "This installation does not contain the P2 result files. The application shows nothing rather than inventing a number.",
      });
      return;
    }
    const auroc = Number(p2.auroc);
    const pct = (auroc * 100).toFixed(1);
    const n = fmtInt(p2.n_queries);
    const cons = p2.consistency || {};
    const demoNote = IS_DEMO ? `
      <div class="callout callout-demo">
        <strong>Synthetic demo result — not a research finding</strong>
        <p>This number was produced by the generated demo fixture, not by the real
           experiment. The production instance reports the AUROC recorded in the frozen
           P2 run artifacts; those files are never present on a demo instance.</p>
      </div>` : "";
    host.innerHTML = `
      ${demoNote}
      <div class="result-hero">
        <div>
          <div class="result-number">${auroc.toFixed(3).replace(".", "<span class='result-dec'>.</span>")}</div>
          <div class="result-caption">AUROC · P2 similarity evaluation</div>
          <div class="result-exact" title="The value exactly as recorded in the artifacts">as recorded: ${esc(String(p2.auroc))}</div>
        </div>
        <div class="result-copy">
          <p><strong>What ${auroc.toFixed(3)} means.</strong> AUROC is a
          <strong>ranking-discrimination measure</strong>: approximately the probability
          that a randomly selected image with the glaucoma label receives a higher
          similarity score than a randomly selected image without one, drawn from the
          held-out set. A ranking with no signal scores 0.500; a perfect ranking scores
          1.000.</p>
          <p><strong>What it does not mean.</strong> It is <strong>not diagnostic
          accuracy</strong>, and it does not mean the system is “correct
          ${Math.round(auroc * 100)}% of the time” — no decision threshold is applied and
          no diagnosis is made. It describes how well the frozen similarity scores order
          ${n} held-out images by their recorded research label, and nothing more. It
          supports no clinical claim.</p>
        </div>
      </div>

      <div class="gauge" role="img"
           aria-label="Gauge: AUROC ${auroc.toFixed(3)} on a scale from 0 to 1, chance level 0.5">
        <div class="gauge-track">
          <div class="gauge-fill" style="width:${pct}%"></div>
          <div class="gauge-chance" style="left:50%"></div>
          <div class="gauge-label chance" style="left:50%">chance · 0.500</div>
          <div class="gauge-result" style="left:${pct}%"></div>
          <div class="gauge-label result" style="left:${pct}%">${auroc.toFixed(3)}</div>
        </div>
        <div class="gauge-ends"><span>0.000</span><span>1.000</span></div>
      </div>

      <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:30px">
        <span class="chip">${n} held-out queries</span>
        <span class="chip">frozen results · never re-run</span>
        ${cons.performed
          ? `<span class="chip chip-ok">verified: recorded value reproduced from frozen files</span>`
          : `<span class="chip chip-warn">verification skipped</span>`}
      </div>`;
  } catch (err) {
    if (host.isConnected) host.innerHTML = errorState(err.message, loadResult, { title: "The recorded result could not be loaded" });
  }
}

const FALLBACK_LIMITS = [
  "Visual similarity is not a diagnosis: neighbours carry the corpus’s labels, never a judgment about any patient.",
  "The AUROC reported here measures how well similarity orders images by a recorded label — it is not diagnostic accuracy.",
  "The model is a frozen pretrained baseline: it was never fine-tuned for this task, and nothing was clinically validated.",
  "One dataset, one imaging modality; no external validation and no reader study.",
  "Results are served exactly as recorded — the application never re-ranks, so it adds no new findings.",
];

async function loadLimits() {
  const host = $("#find-limits");
  if (!host) return;
  let limits = FALLBACK_LIMITS;
  try {
    const dash = await api("/api/dashboard");
    if (Array.isArray(dash.limitations) && dash.limitations.length) limits = dash.limitations;
  } catch (_e) { /* fall back to the built-in wording */ }
  if (!host.isConnected) return;
  host.innerHTML = `
    <div class="callout" style="max-width:74ch">
      <strong>The one-line version</strong>
      <p>A score meaningfully above 0.500 means the similarity ranking discriminates
         like-labelled images better than chance — a promising retrieval signal,
         lightyears from a clinical tool.</p>
    </div>
    <ul style="margin-top:24px;padding-left:20px;max-width:74ch;display:grid;gap:12px">
      ${limits.map((l) => `<li class="muted" style="font-size:15.5px;line-height:1.65">${esc(l)}</li>`).join("")}
    </ul>`;
}

async function loadStatus() {
  const host = $("#find-status");
  if (!host) return;
  let p2Present = false;
  let p1Present = false;
  try {
    const ev = await api("/api/evaluation");
    p2Present = Boolean(ev.p2 && ev.p2.present);
    p1Present = Boolean(ev.p1 && ev.p1.present);
  } catch (_e) { /* status rows will show absence */ }
  if (!host.isConnected) return;

  const rows = [
    {
      state: p2Present ? "done" : "absent",
      name: "P2 · glaucoma similarity evaluation",
      note: p2Present ? "Complete — result reported above" : "No recorded report in this installation",
    },
    {
      state: p1Present ? "done" : "none",
      name: "P1 · image → text retrieval evaluation",
      note: p1Present ? "Complete — see the technical appendix" : "No recorded report in this installation",
    },
    { state: "none", name: "Fine-tuning the retrieval model", note: "Not performed — the pretrained baseline is used as-is" },
    { state: "none", name: "Training stages (DPO / LLaVA)", note: "Not implemented in this project" },
    { state: "none", name: "Multi-dataset validation", note: "Not performed" },
    { state: "none", name: "Clinical validation / reader study", note: "Not performed — and out of scope for this demonstration" },
  ];
  host.innerHTML = `<div class="status-list">${rows.map((r) => `
    <div class="status-row">
      <span class="status-dot ${r.state}" aria-hidden="true"></span>
      <span class="status-name">${esc(r.name)}</span>
      <span class="status-note">${esc(r.note)}</span>
    </div>`).join("")}</div>`;
}

async function loadTech() {
  const host = $("#find-tech");
  if (!host) return;
  try {
    const ev = await api("/api/evaluation");
    const p2 = ev.p2 || {};
    const p1 = ev.p1 || {};
    if (!host.isConnected) return;

    const consistency = p2.consistency || {};
    host.innerHTML = `
      <details class="disclose">
        <summary>Recorded evaluation summary (raw)</summary>
        <div class="disclose-body">
          ${kvTable(flatten(p2.summary || {}).slice(0, 40))}
        </div>
      </details>

      <details class="disclose">
        <summary>Verification of the reported number</summary>
        <div class="disclose-body">
          ${consistency.performed ? kvTable([
            ["Method", consistency.method || "—"],
            ["Recomputed AUROC", consistency.recomputed_auroc],
            ["Recorded AUROC", consistency.reported_auroc],
            ["Absolute difference", consistency.abs_diff],
            ["Neighbours used (k)", consistency.k],
            ["Tolerance", "1e-12 — a mismatch serves an error instead of a number"],
          ]) : `<p class="muted" style="margin:0">${esc(consistency.reason || "Verification was not performed.")}</p>`}
        </div>
      </details>

      <details class="disclose">
        <summary>Full recorded report</summary>
        <div class="disclose-body">
          ${p2.report_md ? renderMd(p2.report_md)
            : `<p class="muted" style="margin:0">No report.md found at
               <span class="mono">${esc((p2.files || {}).report || "the configured run directory")}</span>.</p>`}
        </div>
      </details>

      <details class="disclose">
        <summary>Provenance (recorded, never modified)</summary>
        <div class="disclose-body">
          ${p2.provenance ? kvTable(flatten(p2.provenance).slice(0, 60))
            : `<p class="muted" style="margin:0">No provenance file found.</p>`}
        </div>
      </details>

      <details class="disclose">
        <summary>P1 · image → text experiment</summary>
        <div class="disclose-body">
          ${p1.present ? `
            ${kvTable(flatten(p1.summary || {}).slice(0, 40))}
            ${p1.report_md ? `<div style="margin-top:16px">${renderMd(p1.report_md)}</div>` : ""}`
          : `<p class="muted" style="margin:0">No P1 report is present in this installation —
             nothing is computed to fill the gap.</p>`}
        </div>
      </details>`;
  } catch (err) {
    if (host.isConnected) host.innerHTML = errorState(err.message, loadTech, { title: "Technical appendix unavailable" });
  }
}

/* ============================================================== ABOUT ==== */
async function renderAbout(root) {
  root.innerHTML = `
    <header class="page-head">
      <span class="eyebrow">About</span>
      <h1 class="page-title">A research viewer for<br>medical image retrieval.</h1>
      <p class="page-deck">
        What this project is, what it is built from, and where it stops.
      </p>
    </header>

    <div class="prose">
      <h2><span class="sec-idx">01 · Purpose</span>Why MMed-RAG exists</h2>
      <p class="lede">
        MMed-RAG is a <strong>read-only research demonstration</strong> of one idea:
        finding medically similar images by visual resemblance. It lets anyone explore
        a real retinal-image library, see what a frozen model considers similar, and
        read the completed experiments — with their limits stated as plainly as their
        results.
      </p>
      <p>It is deliberately not a product, not a diagnostic tool, and not a service.
      It never uploads anything, never modifies the research artifacts, and never
      claims more than the recorded files support.</p>

      <h2><span class="sec-idx">02 · Dataset</span>The images</h2>
      <p id="about-dataset">${skeleton(80)}</p>
      <ul>
        <li id="about-images">${skeleton(44)}</li>
        <li id="about-license">${skeleton(44)}</li>
        <li>Demographics are sensitive: they stay hidden until you explicitly ask to
            see them, one record at a time.</li>
      </ul>

      <h2><span class="sec-idx">03 · Method</span>How the research works</h2>
      <ul>
        <li id="about-embed">${skeleton(44)}</li>
        <li><strong>Search by resemblance.</strong> Similarity is cosine distance over
            those fingerprints. The top matches for every test image were computed once
            during the study and frozen to disk.</li>
        <li><strong>Measure afterwards.</strong> Two evaluations were recorded: P1
            (image → its written description) and P2 (do neighbours’ glaucoma labels
            order better than chance?). This viewer only reads those records.</li>
        <li><strong>Verify, don’t trust.</strong> When labels are present, the
            application re-derives the reported score from the frozen files and refuses
            to display it if the two disagree.</li>
      </ul>

      <h2><span class="sec-idx">04 · Technology</span>What it is built from</h2>
      <p>A small, dependency-light stack chosen for reproducibility on ordinary
      hardware — no GPU, no cloud, no build step:</p>
      <div class="tech-tags">
        <span class="tech-tag">Python 3.11</span>
        <span class="tech-tag">FastAPI + uvicorn</span>
        <span class="tech-tag">Vanilla JavaScript</span>
        <span class="tech-tag">Hand-written CSS design system</span>
        <span class="tech-tag">Standard-library NPZ &amp; PNG codecs</span>
        <span class="tech-tag">NumPy (recorded ranking run only)</span>
        <span class="tech-tag">Read-only SQLite / Postgres run history (optional)</span>
      </div>

      <h2><span class="sec-idx">05 · Limits</span>Where it stops</h2>
      <div class="callout">
        <strong>Research demonstration only</strong>
        <p>Not intended for diagnosis, clinical decisions, or patient care. Retrieval
           label-transfer is a research proxy for ranking quality — never a clinical
           diagnosis. The reported AUROC is a retrieval metric, not diagnostic accuracy.</p>
      </div>
      <ul>
        <li>Single dataset and single imaging modality; no external validation,
            no reader study, no clinical ground truth beyond recorded labels.</li>
        <li>The retrieval model is a frozen pretrained baseline — never fine-tuned,
            never clinically validated.</li>
        <li>Visual similarity between two images says nothing about whether they
            share a condition.</li>
        <li>Results are shown exactly as recorded; fixing a result would mean
            re-running the research, which this application never does.</li>
      </ul>

      <p class="muted" style="margin-top:36px;font-size:14px">
        Upstream project: MMed-RAG (pinned revision in
        <span class="mono">vendor/PIN</span>) · provenance in
        <span class="mono">PROVENANCE.md</span> · full application guide in
        <span class="mono">docs/APP_GUIDE.md</span>.
      </p>
    </div>`;

  try {
    const stats = await api("/api/dataset/stats");
    const host = $("#about-dataset");
    if (host && host.isConnected) {
      const s = stats.splits || {};
      const im = imageFacts(stats.image);
      host.innerHTML = `
        <strong>${fmtInt(stats.records_total)} retinal image records</strong> —
        ${fmtInt(s.Training)} training · ${fmtInt(s.Validation)} validation ·
        ${fmtInt(s.Test)} held-out test — each stored as
        ${im.dims ? esc(im.dims) : "—"}${im.palette ? ` ${esc(im.palette)}` : ""} pixels
        under the <code>${esc(im.member || "—")}</code> key.`;
    }
  } catch (err) {
    const host = $("#about-dataset");
    if (host) host.innerHTML = errorState(err.message, () => route(), { title: "Dataset summary unavailable" });
  }
  loadAboutFacts();
}

/* identity / licence / embedding bullets — dashboard-backed (Stage 4) */
async function loadAboutFacts() {
  let d = null;
  try {
    d = await dashFacts();
  } catch (err) {
    const msg = `Dataset details unavailable (${err.message}).`;
    ["#about-images", "#about-license", "#about-embed"].forEach((id) => {
      const el = $(id);
      if (el && el.isConnected) el.innerHTML = `<span class="muted">${esc(msg)}</span>`;
    });
    return;
  }
  const f = datasetFacts(d);
  const im = imageFacts(d.dataset && d.dataset.image);
  const mf = modelFacts(d);
  const set = (id, html) => {
    const el = $(id);
    if (el && el.isConnected) el.innerHTML = html;
  };
  set("#about-images",
    `<strong>${esc(f.name)}</strong> ${esc(pluralModality(f.modality))} in NPZ containers — ` +
    `a <code>${esc(im.member)}</code> image per record${im.palette ? ` (${esc(im.palette)})` : ""}, ` +
    `plus demographics and a recorded glaucoma label used only for evaluation.`);
  set("#about-license",
    `Licensed <strong>${esc(f.license.name)}</strong>: local research use only — ` +
    `no redistribution, no derivatives. Images never leave the machine through ` +
    `this application; there are no upload endpoints.`);
  set("#about-embed",
    `<strong>Embed once.</strong> Every image is converted to a numeric ` +
    `fingerprint offline with a pretrained vision model ` +
    `(${esc(mf.label)}, ${esc(mf.precision)}). The application never runs the model.`);
}

/* ------------------------------------------------------------------ boot */
function showDemoBanner() {
  const banner = $("#demo-banner");
  banner.hidden = false;
  banner.className = "demo-banner";
  banner.innerHTML = `<strong>Synthetic demo dataset.</strong> Records, images and results on this
    instance are generated fixtures for interface testing — not the real experiment.`;
}

/* hero note — identity line filled from the dashboard; empty (never
   wrong) when the API is unreachable */
function loadHeroNote() {
  const host = $("#hero-note");
  if (!host) return;
  dashFacts().then((d) => {
    const name = datasetFacts(d).name;
    if (host.isConnected && name) {
      host.textContent = `Read-only · real ${name} dataset · nothing is ever uploaded`;
    }
  }).catch(() => { /* leave the note empty rather than name the wrong dataset */ });
}

/* footer dataset line — filled from the dashboard; empty (never wrong)
   when the API is unreachable */
function loadFootDataset() {
  const host = $("#foot-dataset");
  if (!host) return;
  dashFacts().then((d) => {
    const f = datasetFacts(d);
    if (host.isConnected && f.name && f.license.name) {
      host.textContent =
        `Dataset: ${f.name}, ${f.license.name.replace(/ /g, "\u00a0")} — ${f.license.terms} `;
    }
  }).catch(() => { /* keep the generic footer */ });
}

(function boot() {
  loadFootDataset();
  api("/api/health")
    .then((h) => {
      IS_DEMO = Boolean(h.demo);
      if (h.demo) showDemoBanner();
    })
    .catch(() => { /* views render their own error states; assume production */ })
    .finally(() => {
      if (!location.hash) history.replaceState(null, "", "#/home");
      route();
    });
})();
