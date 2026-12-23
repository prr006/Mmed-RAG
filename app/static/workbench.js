"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
};
const name = (domain) => domain === "all" ? "All domains"
  : domain.charAt(0).toUpperCase() + domain.slice(1);
const TEXT_KINDS = {
  clinical_report: "Original report", clinical_note: "Original clinical note",
  image_caption: "Published figure caption", diagnostic_label: "Recorded label, no report",
  generated_description: "Written by GPT-4, not a clinician",
};
let image = null, busy = false, ready = false;

async function ask(url, options) {
  const reply = await fetch(url, options);
  const body = await reply.json().catch(() => ({}));
  if (!reply.ok) {
    throw new Error(typeof body.detail === "string" ? body.detail : `The server answered ${reply.status}.`);
  }
  return body;
}

function problem(text) { $("problem").textContent = text || ""; $("problem").hidden = !text; }

function update() {
  const needsQuestion = $("mode").value !== "evidence";
  $("go").disabled = busy || !ready || !image || (needsQuestion && !$("question").value.trim());
  $("go").textContent = busy ? "Working…" : "Ask";
}

async function setup() {
  try {
    const s = await ask("/api/workbench/status");
    ready = s.ready;
    if (!ready) { $("setup").textContent = `Not ready: ${s.problem}`; return update(); }
    for (const d of [...s.indexed, ...(s.unified_index ? ["all"] : [])]) {
      const option = el("option", "", name(d)); option.value = d; $("domain").append(option);
    }
    if (!s.domain_head) { $("domain").options[0].remove(); }
    const notes = [`Searches ${s.indexed.map(name).join(", ").toLowerCase()}.`];
    if (s.indexed.some((d) => s.domains[d].index.substitute_data)) {
      notes.push("Some of these are small stand-in datasets.");
    }
    if (!s.can_generate) {
      for (const option of [...$("mode").options]) option.disabled = option.value !== "evidence";
      $("mode").value = "evidence";
      notes.push("The answering model is not installed, so only retrieved records are shown.");
    }
    $("setup").textContent = notes.join(" ");
  } catch (error) { $("setup").textContent = `Not ready: ${error.message}`; }
  update();
}

function choose(file) {
  if (!file) return;
  if (file.size > 30 * 1024 * 1024) return problem("The image is larger than 30 MB.");
  problem("");
  const reader = new FileReader();
  reader.onload = () => {
    image = reader.result.slice(reader.result.indexOf(",") + 1);
    $("preview").src = reader.result; $("preview").hidden = false; $("drop-text").hidden = true;
    update();
  };
  reader.onerror = () => problem("The image could not be read.");
  reader.readAsDataURL(file);
}

function answers(result) {
  const block = el("section", "wb-block wb-answers");
  for (const [key, title] of [["rag", "With retrieval"], ["no_rag", "Without retrieval"]]) {
    const a = result.answers[key];
    if (!a) continue;
    const card = el("article", "wb-answer");
    card.append(el("h2", "", title), el("p", "lead", a.answer));
    const list = el("dl");
    const parts = [["In the image", a.image], ["In the records", key === "rag" ? a.evidence : null]];
    for (const [label, text] of parts) if (text) list.append(el("dt", "", label), el("dd", "", text));
    card.append(list);
    if (a.invented_citations.length) {
      card.append(el("p", "wb-warning", `Cites records that do not exist: ${a.invented_citations.join(", ")}.`));
    }
    if (a.finish_reason === "length") card.append(el("p", "wb-warning", "The answer was cut off."));
    card.append(el("p", "wb-meta", `${a.seconds} s`));
    block.append(card);
  }
  return block;
}

function records(job) {
  const r = job.result.retrieval;
  const block = el("section", "wb-block");
  block.append(el("h2", "", "Retrieved records"));
  for (const w of r.evidence.warnings) block.append(el("p", "wb-warning", w));
  if (r.index.substitute_data) {
    block.append(el("p", "wb-warning", "This corpus is a stand-in, not the project's main dataset."));
  }
  block.append(el("p", "", r.selection.explanation),
    el("p", "wb-meta", `Uncertainty from the records: ${r.evidence.uncertainty}. This is not a calibrated estimate.`));
  const list = el("ol", "wb-records");
  for (const c of r.candidates) {
    const item = el("li", c.kept ? "" : "out");
    const picture = el("img");
    picture.alt = `Image of record ${c.record_id}`; picture.loading = "lazy";
    picture.src = `/api/workbench/jobs/${job.id}/images/${c.rank}`;
    const body = el("div");
    const line = el("p");
    if (c.shown_as) line.append(el("span", "wb-cite", c.shown_as));
    line.append(TEXT_KINDS[c.text_type]);
    if (!c.kept) line.append(`. Not used: ${c.reason}`);
    body.append(line, el("blockquote", "", c.text.length > c.snippet.length ? `${c.snippet}…` : c.snippet));
    if (c.diagnosis && c.text_type !== "diagnostic_label") body.append(el("p", "", `Diagnosis: ${c.diagnosis}`));
    body.append(el("p", "wb-meta", [name(c.domain), c.dataset, c.record_id,
      `similarity ${c.score.toFixed(3)}`, c.license].join(" · ")));
    item.append(picture, body); list.append(item);
  }
  block.append(list, el("p", "wb-meta", `Similarity is a ${r.score_note}.`));
  return block;
}

function show(job) {
  const out = $("result"), result = job.result;
  out.replaceChildren();
  const domain = el("section", "wb-block");
  if (!result.domain) {
    domain.append(el("h2", "", "The domain was not recognised"),
      el("p", "", `${result.domain_choice.reason}. Choose the domain yourself to search anyway.`));
    out.append(domain);
    return;
  }
  if (Object.keys(result.answers).length) out.append(answers(result));
  const shares = result.domain_choice.shares;
  const how = shares ? `Detected from the image: ${Object.entries(shares).sort((a, b) => b[1] - a[1])
    .map(([d, v]) => `${d} ${(100 * v).toFixed(0)}%`).join(", ")}.` : "Chosen by you.";
  domain.append(el("h2", "", name(result.domain)), el("p", "wb-meta", how));
  out.append(domain, records(job), el("p", "wb-meta", `Saved in ${result.folder}`));
}

async function follow(id) {
  for (let lost = 0; ;) {
    await new Promise((resolve) => setTimeout(resolve, 1000));
    let job;
    try { job = await ask(`/api/workbench/jobs/${id}`); lost = 0; } catch (error) {
      if (++lost > 5) throw error;
      continue;
    }
    if (job.state === "failed") throw new Error(job.error);
    if (job.state === "done") return job;
    $("result").replaceChildren(el("p", "wb-empty", `${job.step}…`));
  }
}

$("ask").addEventListener("submit", async (event) => {
  event.preventDefault();
  if ($("go").disabled) return;
  busy = true; problem(""); update();
  try {
    const { id } = await ask("/api/workbench/jobs", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image, question: $("question").value, domain: $("domain").value,
        mode: $("mode").value, direction: $("direction").value }),
    });
    show(await follow(id));
  } catch (error) {
    problem(error.message);
    $("result").replaceChildren(el("p", "wb-empty", "No answer was produced."));
  }
  busy = false; update();
});
$("file").addEventListener("change", (event) => choose(event.target.files[0]));
for (const kind of ["dragover", "dragleave", "drop"]) {
  $("drop").addEventListener(kind, (event) => {
    event.preventDefault();
    $("drop").classList.toggle("over", kind === "dragover");
    if (kind === "drop") choose(event.dataTransfer.files[0]);
  });
}
for (const id of ["question", "mode"]) $(id).addEventListener("input", update);
setup();
