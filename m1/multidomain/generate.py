"""Answers from Qwen3-VL, run by llama.cpp, with and without the retrieved records.

Both conditions send the same image, question and reply form. The one with retrieval adds
the kept records, each marked with what kind of text it is. The server process and its
checks (the image must reach the model, an empty reply is an error) are the project's
:class:`~m1.inference.medgemma.LlamaServer`; only the model's own settings differ.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from m1.inference.answer_case import plain, png_bytes
from m1.inference.medgemma import GenerationError, LlamaServer
from m1.inference.telemetry import ram_mib
from m1.multidomain.schema import IMAGE_KINDS

RAG, NO_RAG = "rag", "no_rag"
DISCLAIMER = "Research prototype: not for diagnosis or patient care."
#: Longest image side sent to the model, and room for all records in the prompt.
MAX_SIDE, MAX_EVIDENCE_CHARS = 1280, 6000
#: Qwen3-VL uses one token per 32x32 pixels; the server keeps an image within these bounds.
MIN_IMAGE_TOKENS, MAX_IMAGE_TOKENS = 256, 1024
CONTEXT_TOKENS = 4096
#: Loading the 2.5 GB model with less than this free would push Windows into swapping.
NEED_FREE_MIB = 3500

TEXT_KINDS = {
    "clinical_report": "original report of another patient",
    "clinical_note": "original clinical note of another patient",
    "image_caption": "caption of a published figure",
    "diagnostic_label": "recorded label of another image; no report exists",
    "generated_description": "GPT-4 summary of another patient's note",
}

#: Both conditions share this frame word for word; only the two slots for records differ.
#: (The project's FairVLMed prompts tell only the no-retrieval model to hold back, which
#: would favour one side of the comparison.)
PROMPT = """\
You are provided with a {image_kind} and an image-related question.
{records}
Answer the question from what is visible in the image. If the answer cannot be established, \
say so.

Question: {question}

Reply in exactly this form:
Answer: the direct answer. For a yes/no question write Yes, No or Cannot be determined.
Image: one or two sentences on what in the image supports the answer.
Evidence: {evidence}"""

RECORDS = """
These {n} reference record(s) were retrieved for this image. They describe other patients or \
published figures. The diagnostic information in them cannot be directly used as the basis \
for diagnosis, but should only be used for reference and comparison.
{lines}
"""
CITE = "one or two sentences on which records agree or disagree, cited like [R1]."
NOTHING_TO_CITE = "No reference records were supplied."


class Backend(Protocol):
    identity: Mapping[str, Any]

    def answer(self, image_png: bytes, prompt: str) -> dict[str, Any]: ...


class QwenServer(LlamaServer):
    """Qwen3-VL-4B on a 4 GB card: llama.cpp puts on the GPU what fits, the rest stays in RAM."""

    def __init__(self, executable: Path, model: Path, projector: Path, log_path: Path, *,
                 identity: Mapping[str, Any], gpu_layers: int | None = None,
                 cpu_only: bool = False) -> None:
        for path in (executable, model, projector):
            if not Path(path).is_file():
                raise GenerationError(f"not found: {path}")
        free = ram_mib()["available"]
        if free is not None and free < NEED_FREE_MIB:
            raise GenerationError(f"only {free} MB of memory are free and {NEED_FREE_MIB} are "
                                  "needed; close other programs first")
        super().__init__(executable, model, projector, log_path, identity=identity,
                         image_tokens=MIN_IMAGE_TOKENS)
        # Every option was looked up in llama.cpp b13649's common/arg.cpp.
        self.command = [
            str(executable), "-m", str(model), "--mmproj", str(projector),
            "--host", "127.0.0.1", "--port", str(self.port),
            "-c", str(CONTEXT_TOKENS), "-np", "1", "--cache-ram", "0", "--no-mmproj-offload",
            "--image-min-tokens", str(MIN_IMAGE_TOKENS),
            "--image-max-tokens", str(MAX_IMAGE_TOKENS),
            "--reasoning", "off", "--jinja", "--offline", "--no-ui", "-lv", "4",
        ]
        if cpu_only:
            self.command += ["--device", "none"]
        elif gpu_layers is not None:
            self.command += ["-ngl", str(gpu_layers)]
        else:
            self.command += ["--fit-target", "512"]


def shrink(image: Any) -> Any:
    copy = image.convert("RGB")
    copy.thumbnail((MAX_SIDE, MAX_SIDE))
    return copy


def shown_records(retrieval: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The kept records as the model reads them: identical texts once, with their number."""
    order: dict[str, dict[str, Any]] = {}
    for c in retrieval["candidates"]:
        if c["shown_as"]:
            entry = order.setdefault(c["shown_as"], {
                "label": c["shown_as"], "text": " ".join(c["text"].split()),
                "text_type": c["text_type"], "record_ids": []})
            entry["record_ids"].append(c["record_id"])
    room = MAX_EVIDENCE_CHARS // max(1, len(order))
    for entry in order.values():
        entry["cut"] = len(entry["text"]) > room
        entry["text"] = entry["text"][:room]
    return list(order.values())


def build_prompt(question: str, domain: str, records: Sequence[Mapping[str, Any]]) -> str:
    question = plain(question)
    if not question:
        raise GenerationError("the question is empty")
    lines = []
    for r in records:
        times = len(r["record_ids"])
        note = TEXT_KINDS[r["text_type"]] + (f"; retrieved {times} times" if times > 1 else "")
        lines.append(f"[{r['label']}] ({note}) {r['text']}")
    return PROMPT.format(
        image_kind=IMAGE_KINDS[domain], question=question,
        records=RECORDS.format(n=len(lines), lines="\n".join(lines)) if lines else "",
        evidence=CITE if lines else NOTHING_TO_CITE)


_PART = re.compile(r"^\W*(Answer|Image|Evidence)\W*?:\**\s*(.*?)"
                   r"(?=^\W*(?:Answer|Image|Evidence)\W*?:|\Z)", re.S | re.M | re.I)


def parse(text: str, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The parts of a reply and its citations, including any that do not exist."""
    parts = {name.lower(): value.strip() for name, value in _PART.findall(text)}
    cited = list(dict.fromkeys(re.findall(r"\bR\d+\b", text)))
    known = {r["label"] for r in records}
    wanted = {"answer", "image", "evidence"} if records else {"answer", "image"}
    return {
        "answer": parts.get("answer", text.strip()), "image": parts.get("image"),
        "evidence": parts.get("evidence"), "followed_form": wanted <= set(parts),
        "cited": [c for c in cited if c in known],
        "invented_citations": [c for c in cited if c not in known]}


def generate(backend: Backend, image: Any, question: str, domain: str,
             retrieval: Mapping[str, Any] | None) -> dict[str, Any]:
    """One answer. Without usable evidence the prompt is exactly the no-retrieval one."""
    records = shown_records(retrieval) if retrieval else []
    prompt = build_prompt(question, domain, records)
    clock = time.perf_counter()
    reply = backend.answer(png_bytes(shrink(image)), prompt)
    return {
        "condition": RAG if retrieval is not None else NO_RAG, "prompt": prompt,
        "records": records, "raw": reply["text"], **parse(reply["text"], records),
        "seconds": round(time.perf_counter() - clock, 2),
        "tokens": {k: reply.get(k) for k in ("prompt_tokens", "image_tokens", "answer_tokens")},
        "finish_reason": reply.get("finish_reason"), "timings": reply.get("timings"),
        "disclaimer": DISCLAIMER}
