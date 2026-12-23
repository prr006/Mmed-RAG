"""One image and one question, answered from retrieved reports.

    image -> RN50 vector -> search over the training reports -> context selection
          -> MedGemma with the image, the question and the kept reports -> record

Every run writes a record, including a failed one. Two checks guard the evidence:

* an image from the dataset must reproduce its stored vector, otherwise the encoder is
  not the one the index was built with;
* each candidate report is encoded again and must reproduce the vector that was
  searched, so the text shown is the text that was scored.

The search gets a :class:`SearchInput`: the image and the reports to leave out. It never
gets the question, the published answer or anything else known about the patient.

The control condition, ``no_rag``, is MedGemma with the image and the question alone. The
first line above does not run at all: no encoder, no search, no reports.

Nothing here knows a dataset by name. Metric, search depth and vector size come from the
index's :class:`DatasetSpec`; the wording for its images comes from the caller.
"""

from __future__ import annotations

import hashlib
import io
import json
import platform
import re
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from m1 import config
from m1.dataset import DatasetSpec, describe_binding, require_compatible
from m1.embedding.rn50 import MIN_AGREEMENT, agreement
from m1.inference import medgemma
from m1.inference.harness import (
    NO_RAG,
    RAG,
    EvidencePacket,
    InferenceError,
    InferenceRequest,
)
from m1.inference.telemetry import gpu, process_peak_mib, ram_mib
from m1.retrieval.context_selection import DEFAULT_GAMMA, RULE, select_context
from m1.retrieval.numpy_backend import numpy_available, search_auto
from m1.retrieval.ranking import Ranked

SCHEMA = "m1.workflow/1"
DISCLAIMER = "Research prototype: not for diagnosis or patient care."

#: The reference-report wording is upstream's (its alignment prompts for both domains).
#: Numbering the reports, saying they are other patients', and the reply form are ours.
#: The harness's own template is not used: it asks for an answer from the evidence alone,
#: and here the evidence is about other patients.
PROMPT = """\
You are provided with a {image_kind}, an image-related question and {n} reference \
report(s). The reports describe other patients whose records were retrieved for this image.
{reports}

Please answer the question based on the image and the reference reports. It should be \
noted that the diagnostic information in the reference reports cannot be directly used \
as the basis for diagnosis, but should only be used for reference and comparison.

Question: {question}

Reply in exactly this form:
Answer: the direct answer. For a yes/no question write Yes, No or Cannot be determined.
Image: one or two sentences on what in the image supports the answer.
Evidence: one or two sentences on which reports agree or disagree, cited like [R1]."""

#: The prompt of the control condition. Its reply form is that of PROMPT, line for line; the
#: last line is a fixed sentence, and the only place that speaks of reports.
IMAGE_ONLY_PROMPT = """\
You are provided with a {image_kind} and an image-related question.

Please answer the question based only on what is visible in the image. Do not state findings \
that cannot be seen in it. If the image alone cannot establish the answer, say so.

Question: {question}

Reply in exactly this form:
Answer: the direct answer. For a yes/no question write Yes, No or Cannot be determined.
Image: one or two sentences on what in the image supports the answer.
Evidence: No reference reports were supplied."""


class WorkflowError(InferenceError):
    """The case cannot be answered honestly with the inputs given."""


@dataclass(frozen=True)
class SearchInput:
    """All that search and context selection get to see of a :class:`Case`."""

    name: str
    image: Any
    #: Used only to check the encoder. The search uses the vector made from the image.
    stored_vector: Sequence[float] | None
    leave_out: Mapping[str, str]


@dataclass(frozen=True)
class Case:
    """An image and a question, plus where both came from."""

    name: str
    image: Any                      # PIL image, full size
    question: str
    image_kind: str                 # what the prompt calls the image
    #: Shown in the record only. Nothing in here is ever sent to the model.
    source: Mapping[str, Any] = field(default_factory=dict)
    #: The stored vector of a dataset image, used only to check the encoder.
    stored_vector: Sequence[float] | None = None
    #: Reports the search must skip for this case, and why. A training record that repeats
    #: a test patient's own words would otherwise show the model that patient's report.
    leave_out: Mapping[str, str] = field(default_factory=dict)

    def for_search(self) -> SearchInput:
        return SearchInput(self.name, self.image, self.stored_vector, self.leave_out)


@dataclass(frozen=True)
class ReportIndex:
    """A dataset's training reports and their vectors, row for row."""

    spec: DatasetSpec
    report_ids: Sequence[str]
    texts: Sequence[str]
    vectors: Sequence[Sequence[float]]
    vectors_sha256: str
    source: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        declared = self.spec.embedding
        counts = {len(self.report_ids), len(self.texts), len(self.vectors), declared.text_count}
        if len(counts) != 1 or any(len(v) != declared.dim for v in self.vectors):
            raise WorkflowError(
                f"{self.spec.dataset_id} declares {declared.text_count} reports with vectors of "
                f"{declared.dim} values; got {len(self.report_ids)} ids, {len(self.texts)} texts "
                f"and {len(self.vectors)} vectors, or a vector of another size"
            )

    def search(
        self, queries: Sequence[Sequence[float]], *, skip_rows: Iterable[int] = ()
    ) -> tuple[tuple[Ranked, ...], ...]:
        """The closest reports for each query, by the metric and depth the spec declares."""
        rules = require_compatible(self.spec)
        if rules.tie_break != "score_desc,id_asc" or rules.similarity_transform is not None:
            raise WorkflowError(f"{self.spec.dataset_id} declares a ranking this search lacks")
        return search_auto(
            range(len(self.texts)), self.vectors, queries, rules.k_store, metric=rules.metric,
            exclude_ids=skip_rows, backend=exact_backend(),
        ).results


def exact_backend() -> str:
    """The exact search's fast form where NumPy exists; both rank alike."""
    return "numpy" if numpy_available() else "stdlib"


def plain(question: str) -> str:
    """Published questions carry an ``<image>`` mark; the image is sent on its own."""
    return " ".join(question.replace("<image>", " ").split())


def evidence_packet(name: str, retrieval: Mapping[str, Any]) -> EvidencePacket:
    """The kept reports as the harness carries them."""
    kept = [c for c in retrieval["candidates"] if c["shown_as"]]
    return EvidencePacket(
        query_id=name,
        document_ids=tuple(c["report_id"] for c in kept),
        texts=tuple(c["text"] for c in kept),
        k=len(kept),
        gamma=retrieval["selection"]["gamma"],
        corpus_artifact_sha256=retrieval["corpus"]["vectors_sha256"],
    )


def build_request(
    case: Case, retrieval: Mapping[str, Any] | None, condition: str = RAG
) -> InferenceRequest:
    """The harness's request; it refuses an empty question, mismatched evidence, RAG without
    evidence and ``no_rag`` with it."""
    return InferenceRequest(
        request_id=case.name, query_id=case.name, question=plain(case.question),
        condition=condition,
        packet=None if retrieval is None else evidence_packet(case.name, retrieval))


def build_prompt(request: InferenceRequest, image_kind: str) -> str:
    if request.condition == NO_RAG:
        return IMAGE_ONLY_PROMPT.format(image_kind=image_kind, question=request.question)
    texts = request.packet.texts if request.packet else ()
    return PROMPT.format(
        image_kind=image_kind, n=len(texts), question=request.question,
        reports="\n".join(f"[R{n}] {' '.join(text.split())}" for n, text in enumerate(texts, 1)),
    )


def png_bytes(image: Any) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def retrieve(
    case: SearchInput, encoder: Any, index: ReportIndex, *, gamma: float = DEFAULT_GAMMA
) -> dict[str, Any]:
    """Encode the image, search the reports, check the matches, choose how many to keep."""
    clock = time.perf_counter()
    query = encoder.encode_image(case.image)
    encode_s = time.perf_counter() - clock

    match = None
    if case.stored_vector is not None:
        match = agreement(query, case.stored_vector)
        if match < MIN_AGREEMENT:
            raise WorkflowError(
                f"the encoder does not reproduce this image's stored vector "
                f"(cosine {match:.6f}, need {MIN_AGREEMENT}); search results would be meaningless"
            )

    skipped = [row for row, name in enumerate(index.report_ids) if name in case.leave_out]
    if absent := set(case.leave_out) - {index.report_ids[row] for row in skipped}:
        raise WorkflowError(f"to be left out, but not in the index: {', '.join(sorted(absent))}")
    clock = time.perf_counter()
    candidates = [
        {"rank": r.rank, "report_id": index.report_ids[r.item_id], "score": r.score,
         "text": index.texts[r.item_id], "row": r.item_id}
        for r in index.search([query], skip_rows=skipped)[0]
    ]
    search_s = time.perf_counter() - clock
    left_out = []
    for row in skipped:
        name, score = index.report_ids[row], agreement(query, index.vectors[row])
        closer = sum(c["score"] >= score for c in candidates)
        left_out.append({
            "report_id": name, "reason": case.leave_out[name], "score": score,
            "would_have_ranked": closer + 1 if closer < len(candidates) else None})

    clock = time.perf_counter()
    for candidate, vector in zip(
        candidates, encoder.encode_texts([c["text"] for c in candidates])
    ):
        same = agreement(vector, index.vectors[candidate["row"]])
        if same < MIN_AGREEMENT:
            raise WorkflowError(
                f"report {candidate['report_id']} does not match the vector that was searched "
                f"(cosine {same:.6f}); the report texts and vectors are out of step"
            )
        candidate["text_vector_match"] = same
    check_s = time.perf_counter() - clock

    # Different patients can have the same report, word for word. The model sees it once.
    first: dict[str, str] = {}
    for candidate in candidates:
        earlier = first.setdefault(candidate["text"], candidate["report_id"])
        candidate["same_text_as"] = None if earlier == candidate["report_id"] else earlier
        candidate["shown_as"] = None
    distinct = [c for c in candidates if c["same_text_as"] is None]
    chosen = select_context(
        [c["score"] for c in distinct], scale=encoder.logit_scale, gamma=gamma
    )
    for number, candidate in enumerate(distinct[:chosen.k], 1):
        candidate["shown_as"] = f"R{number}"
    found = {
        "encoder": {
            "model": encoder.embedding.display_name, "sha256": encoder.sha256,
            "device": encoder.device, "versions": encoder.versions,
        },
        "stored_vector_match": match,
        "corpus": {"reports": len(index.report_ids), "vectors_sha256": index.vectors_sha256,
                   **index.source},
        "candidates": candidates,
        "left_out": left_out,
        "selection": {
            "rule": RULE, "paper_rule": False, "kept": chosen.k, "gamma": gamma,
            "gamma_tuned": False, "scale": encoder.logit_scale, "k_max": config.K_MAX,
            "gaps": list(chosen.gaps), "stopped_early": chosen.exceeded,
        },
        "timings_s": {"encode_image": encode_s, "search": search_s, "check_reports": check_s},
    }
    found["evidence_sha256"] = evidence_packet(case.name, found).digest
    return found


def _error(exc: Exception) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": str(exc)}


def _retrieve_all(
    cases: Sequence[SearchInput], load_encoder: Callable[[], Any], index: ReportIndex,
    gamma: float,
) -> tuple[list[dict[str, Any]], int | None]:
    """For each case ``{"found": ...}`` or ``{"error": ...}``, and this process's peak memory."""
    results: list[dict[str, Any]] = []
    encoder = load_encoder()
    for case in cases:
        try:
            results.append({"found": retrieve(case, encoder, index, gamma=gamma)})
        except Exception as exc:  # noqa: BLE001 - one bad image must not stop the others
            results.append({"error": _error(exc)})
    return results, process_peak_mib()


def generate(
    case: Case, retrieval: Mapping[str, Any] | None, server: medgemma.LlamaServer,
    condition: str = RAG,
) -> dict[str, Any]:
    """Ask the model, and list which of the given reports its answer cites."""
    request = build_request(case, retrieval, condition)
    ids = request.packet.document_ids if request.packet else ()
    prompt = build_prompt(request, case.image_kind)
    clock = time.perf_counter()
    reply = server.answer(png_bytes(case.image), prompt)
    answer_s = time.perf_counter() - clock
    cited = sorted({int(n) for n in re.findall(r"\bR(\d+)\b", reply["text"])})
    first = re.search(r"^\W*answer\W*:\W*(.+)$", reply["text"], re.I | re.M)
    return {
        **server.identity,
        "command": server.command,
        "placement": server.placement(),
        "sampling": {**medgemma.SAMPLING, "max_tokens": medgemma.MAX_ANSWER_TOKENS},
        "prompt": prompt,
        **reply,
        "direct_answer": first.group(1).strip(" *") if first else None,
        "cited_reports": {f"R{n}": ids[n - 1] for n in cited if 1 <= n <= len(ids)},
        "citations_to_missing_reports": [f"R{n}" for n in cited if not 1 <= n <= len(ids)],
        "answer_s": answer_s,
        "model_load_s": server.load_s,
    }


def new_record(
    case: Case, spec: DatasetSpec, label: str, environment: Mapping[str, Any],
    condition: str = RAG,
) -> dict[str, Any]:
    png = png_bytes(case.image)
    return {
        "schema": SCHEMA,
        "label": f"{label} {DISCLAIMER}",
        "dataset": describe_binding(spec),
        "condition": condition,
        "status": "failed",         # until an answer is in the record
        "stage": "retrieval" if condition == RAG else "generation",
        "error": None,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "case": {
            "name": case.name, "question": plain(case.question),
            "image_size": list(case.image.size),
            "image_png_sha256": hashlib.sha256(png).hexdigest(),
            "source": dict(case.source),
            "source_note": "For the reader only. None of it was sent to the model.",
        },
        "retrieval": None,
        "generation": None,
        "memory_mib": None,
        "uncertainty": "Not measured, so not claimed.",
        "environment": {"python": platform.python_version(), "os": platform.platform(),
                        **environment},
    }


def run_cases(
    cases: Sequence[Case],
    *,
    load_encoder: Callable[[], Any] | None,
    index: ReportIndex | None,
    server: Any,
    out_dir: Path,
    label: str,
    environment: Mapping[str, Any],
    gamma: float = DEFAULT_GAMMA,
    say: Any = print,
    condition: str = RAG,
    spec: DatasetSpec | None = None,
) -> list[dict[str, Any]]:
    """Answer every case and write ``<out_dir>/<case>.json`` for each, failed or not.

    ``load_encoder`` returns the encoder and ``server`` is an unstarted model server.
    Retrieval runs first, in a process of its own: when that ends, all of torch's memory
    is free for the model. ``load_encoder`` must therefore be picklable. ``label`` says in
    every record what this dataset's results stand for.

    With ``condition`` ``no_rag`` there is no retrieval: ``load_encoder``, ``index`` and
    ``gamma`` are not used, and ``spec`` names the dataset, which is otherwise the index's.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = index.spec if condition == RAG else spec
    records = [new_record(case, spec, label, environment, condition) for case in cases]
    ram_before, gpu_before = ram_mib(), gpu()

    def save(record: dict[str, Any]) -> None:
        path = out_dir / f"{record['case']['name']}.json"
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def fail(record: dict[str, Any], error: Mapping[str, str]) -> None:
        record["error"] = dict(error)
        say(f"FAILED  {record['case']['name']} during {record['stage']}: {error['message']}")

    # Every failure belongs in the record, so the handlers below catch all of them.
    retrieval_peak = None
    if condition == RAG:
        say("Encoding the images and searching the reports")
        try:
            with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
                results, retrieval_peak = pool.submit(
                    _retrieve_all, [case.for_search() for case in cases], load_encoder, index,
                    gamma).result()
        except Exception as exc:  # noqa: BLE001 - the encoder did not load, or its process died
            results = [{"error": _error(exc)}] * len(cases)
    else:
        say("No retrieval: the model gets the image and the question, and no reports")
        results = [{"found": None}] * len(cases)
    for case, record, result in zip(cases, records, results):
        error = result.get("error")
        if error is None:
            record["retrieval"] = result["found"]
            try:
                build_request(case, result["found"], condition)  # refuses before the model loads
            except InferenceError as exc:
                error = _error(exc)
        if error is None:
            record["stage"] = "generation"
        else:
            fail(record, error)

    ready = [(c, r) for c, r in zip(cases, records) if r["error"] is None]
    if ready:
        say("Loading MedGemma. The first load can take a few minutes")
        try:
            with server:
                for case, record in ready:
                    say(f"Answering {case.name}")
                    try:
                        record["generation"] = generate(
                            case, record["retrieval"], server, condition)
                        record["status"], record["stage"] = "answered", "done"
                        save(record)  # an interrupted run keeps the answers it has
                    except Exception as exc:  # noqa: BLE001
                        fail(record, _error(exc))
        except Exception as exc:  # noqa: BLE001 - the model itself did not start
            for _, record in ready:
                if record["status"] != "answered" and record["error"] is None:
                    fail(record, _error(exc))

    memory = {
        "ram_total": ram_before["total"], "ram_available_before": ram_before["available"],
        "gpu": gpu_before, "retrieval_process_peak": retrieval_peak,
        "workflow_process_peak": process_peak_mib(), **server.memory.peaks,
    }
    for record in records:
        record["memory_mib"] = memory
        save(record)
    return records
