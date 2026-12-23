"""Image + question workflow: what it must refuse, record, and never send to the model.

GATE: G-RETR. The encoder and the model server are stubs, so nothing here shows that
MedGemma works or answers well. Only a run on real files can show that. The IU-Xray part
uses the made-up annotation tree of ``test_iuxray_adapter`` and no real image.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

from m1.dataset import FAIRVLMED, IU_XRAY, CompatibilityError
from m1.embedding import rn50
from m1.inference import answer_case as A
from m1.inference import medgemma as M
from m1.retrieval.adaptive import Policy, select
from m1.retrieval.context_selection import select_context
from m1.tests.test_iuxray_adapter import _tree
from tools import run_workflow as T
from tools.s4_prepare_p1 import APPROVED_CHECKPOINT_SHA256

GATE = "G-RETR"

#: Ten made-up scores: close together, with one clear drop after the third.
SCORES = [0.420, 0.419, 0.418, 0.405, 0.404, 0.403, 0.402, 0.401, 0.400, 0.399]


def _spec(dataset=FAIRVLMED, *, reports: int = 10, **retrieval):
    """The dataset's own spec with an index small enough to write by hand."""
    return dataclasses.replace(
        dataset,
        embedding=dataclasses.replace(dataset.embedding, dim=2, text_count=reports),
        retrieval=dataclasses.replace(dataset.retrieval, **{"k_store": 10, **retrieval}),
    )


def _raises(exc_type, fn, *, match: str = ""):
    try:
        fn()
    except exc_type as exc:
        assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


class _Image:
    size = (4, 4)

    def convert(self, mode):
        return self

    def save(self, buffer, format):
        buffer.write(b"png")


class _Encoder:
    """Returns set vectors; the text vectors match the index unless ``drift`` is set."""

    logit_scale, sha256, device, versions = 100.0, "0" * 64, "cpu", {}
    embedding = FAIRVLMED.embedding

    def __init__(self, vectors, *, drift: bool = False) -> None:
        self.vectors, self.drift = vectors, drift

    def encode_image(self, image):
        return [1.0, 0.0]

    def encode_texts(self, texts):
        rows = [self.vectors[int(text.split()[1])] for text in texts]
        return rows[::-1] if self.drift else rows


class _Server:
    identity, command, load_s = {"model": "stub"}, [], 0.0

    def __init__(self, text: str = "Answer: Yes.\nEvidence: [R1] and [R7].", *, broken=False):
        self.text, self.broken, self.prompts = text, broken, []
        self.memory = SimpleNamespace(peaks={"model_server_peak": None})

    def __enter__(self):
        if self.broken:
            raise M.GenerationError("the model did not load")
        return self

    def __exit__(self, *exc):
        return None

    def placement(self):
        return []

    def answer(self, png, prompt):
        self.prompts.append(prompt)
        return {"text": self.text, "finish_reason": "stop", "timings": None}


def _index(spec):
    vectors = [[s, (1 - s * s) ** 0.5] for s in SCORES]
    return A.ReportIndex(spec, [f"id-{i}" for i in range(10)],
                         [f"report {i}" for i in range(10)], vectors, "f" * 64)


def _run(*, server, drift=False, stored=(1.0, 0.0), spec=None,
         question="Is there <image> glaucoma?"):
    index = _index(spec or _spec())
    case = A.Case("case", _Image(), question, "fundus image", stored_vector=stored,
                  source={"published_answer": "SECRET-ANSWER"})
    with tempfile.TemporaryDirectory() as folder:
        records = A.run_cases(
            [case], load_encoder=functools.partial(_Encoder, index.vectors, drift=drift),
            index=index, server=server, out_dir=Path(folder), label="A made-up test.",
            environment={}, say=lambda *_: None)
        saved = json.loads((Path(folder) / "case.json").read_text(encoding="utf-8"))
    assert saved == json.loads(json.dumps(records[0]))
    return saved


def _shown(record) -> list[str]:
    return [c["report_id"] for c in record["retrieval"]["candidates"] if c["shown_as"]]


# ----------------------------------------------------------------- selection
def test_selection_stops_at_the_first_clear_drop_where_the_paper_rule_keeps_all() -> None:
    chosen = select_context(SCORES, scale=100.0, gamma=0.5)
    assert (chosen.k, chosen.exceeded) == (3, True)
    assert select(SCORES, Policy("paper", "positive", gamma=0.5)).k == 9


def test_selection_bounds_and_refusals() -> None:
    assert select_context([0.9, 0.1], scale=100.0).k == 1
    assert select_context([0.4] * 12, scale=100.0).k == 9
    assert select_context([0.4], scale=100.0).k == 1
    for scores, scale in (([], 100.0), ([0.1, 0.2], 100.0), ([0.2], 0.0), ([0.2], float("nan"))):
        _raises(ValueError, lambda: select_context(scores, scale=scale))


# ------------------------------------------------------------------ workflow
def test_answer_is_recorded_with_the_evidence_it_was_given() -> None:
    server = _Server()
    record = _run(server=server)
    assert record["case"]["question"] == "Is there glaucoma?"
    assert record["status"] == "answered" and record["generation"]["direct_answer"] == "Yes."
    assert _shown(record) == ["id-0", "id-1", "id-2"]
    assert "[R3] report 2" in server.prompts[0] and "report 3" not in server.prompts[0]
    assert record["generation"]["cited_reports"] == {"R1": "id-0"}
    assert record["generation"]["citations_to_missing_reports"] == ["R7"]


def test_the_published_answer_never_reaches_the_model() -> None:
    server = _Server()
    assert _run(server=server)["case"]["source"]["published_answer"] == "SECRET-ANSWER"
    assert "SECRET" not in server.prompts[0]


def test_wrong_encoder_or_shuffled_reports_stop_before_the_model() -> None:
    for wrong, message in (({"stored": (0.9, 0.4359)}, "stored vector"),
                           ({"drift": True}, "out of step")):
        server = _Server()
        record = _run(server=server, **wrong)
        assert record["status"] == "failed" and message in record["error"]["message"]
        assert server.prompts == [] and record["generation"] is None


def test_a_model_that_does_not_load_leaves_evidence_but_no_answer() -> None:
    record = _run(server=_Server(broken=True))
    assert (record["status"], record["stage"]) == ("failed", "generation")
    assert record["generation"] is None and record["retrieval"]["selection"]["kept"] == 3
    assert "did not load" in record["error"]["message"] and record["memory_mib"]


def test_the_record_names_the_dataset_and_its_declared_binding() -> None:
    for dataset in (FAIRVLMED, IU_XRAY):
        record = _run(server=_Server(), spec=_spec(dataset))
        assert record["dataset"]["dataset_id"] == dataset.dataset_id
        assert record["dataset"]["retrieval"]["metric"] == "cosine"
        assert record["label"] == f"A made-up test. {A.DISCLAIMER}"


def test_an_index_that_does_not_fit_its_spec_is_refused() -> None:
    _raises(A.WorkflowError, lambda: _index(_spec(reports=9)), match="declares 9 reports")
    _raises(A.WorkflowError, lambda: _index(FAIRVLMED), match="1024 values")
    wrong_metric = _spec(similarity="dot", metric="cosine")
    _raises(CompatibilityError, lambda: _index(wrong_metric).search([[1.0, 0.0]]))
    other_order = _spec(tie_break="score_desc,id_desc")
    _raises(A.WorkflowError, lambda: _index(other_order).search([[1.0, 0.0]]), match="ranking")


def test_a_repeated_report_reaches_the_model_once() -> None:
    # Two patients with the same report: same words, so the same vector and score.
    index = _index(_spec())
    index = dataclasses.replace(
        index, texts=[index.texts[0], *index.texts[:1], *index.texts[2:]],
        vectors=[index.vectors[0], *index.vectors[:1], *index.vectors[2:]])
    case = A.Case("case", _Image(), "Is there glaucoma?", "fundus image")
    found = A.retrieve(case, _Encoder(index.vectors), index)
    top = found["candidates"][:4]
    assert [c["same_text_as"] for c in top] == [None, "id-0", None, None]
    assert [c["shown_as"] for c in top] == ["R1", None, "R2", None]
    server = _Server("Answer: No.\nEvidence: [R2].")
    assert A.generate(case, found, server)["cited_reports"] == {"R2": "id-2"}
    assert server.prompts[0].count("report 0") == 1


def test_an_empty_question_is_refused_by_the_harness() -> None:
    server = _Server()
    record = _run(server=server, question=" <image> ")
    assert record["status"] == "failed" and "empty question" in record["error"]["message"]
    assert server.prompts == []


def test_only_the_declared_encoder_is_accepted() -> None:
    assert rn50.CHECKPOINT_SHA256 == APPROVED_CHECKPOINT_SHA256
    assert FAIRVLMED.embedding.model_id == IU_XRAY.embedding.model_id == rn50.MODEL_ID
    other = dataclasses.replace(IU_XRAY.embedding, model_id="ViT-B-32")
    _raises(rn50.EncoderError, lambda: rn50.RN50Encoder(Path("absent"), other), match="ViT-B-32")


# -------------------------------------------------------------- model server
def _reply(content: str, prompt_tokens: int):
    server = M.LlamaServer(Path("x"), Path("m"), Path("p"), Path("log"), identity={})
    server._post = lambda path, body, timeout: (  # type: ignore[method-assign]
        {"tokens": [0] * 50} if path == "/tokenize" else
        {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": prompt_tokens}})
    return server.answer(b"png", "prompt")


def test_an_answer_counts_only_if_the_image_arrived_and_text_came_back() -> None:
    assert _reply("Yes", 50 + 1130)["image_tokens"] == 1130
    _raises(M.GenerationError, lambda: _reply("Yes", 60), match="not the 1120 of an image")
    _raises(M.GenerationError, lambda: _reply("  ", 50 + 1130), match="no answer")


def test_a_missing_server_program_is_an_error() -> None:
    with tempfile.TemporaryDirectory() as folder:
        server = M.LlamaServer(Path(folder) / "absent", Path("m"), Path("p"),
                               Path(folder) / "log", identity={})
        _raises(M.GenerationError, server.__enter__, match="cannot start")


# ----------------------------------------------------------------- the tool
def test_only_fairvlmed_test_images_are_held_out() -> None:
    data = T.FairVLMed.__new__(T.FairVLMed)
    data.records = {"data_00001.npz": SimpleNamespace(split="train")}
    _raises(T.WorkflowError, lambda: data.held_out_case("n", "data_00001.npz", "q", {}),
            match="only test images")
    _raises(T.WorkflowError, lambda: data.held_out_case("n", "data_09999.npz", "q", {}),
            match="not in the FairVLMed image list")


def _ingested(study: str, mapping: str, files: int) -> dict:
    """One study as ``tools/iu_ingest.py`` lists it."""
    return {"study_id": study, "mapping": mapping, "refs": [f"{study}/0.png", f"{study}/1.png"],
            "native_files": [f"{study}-{n + 1}001.png" for n in range(files)]}


def test_iu_xray_uses_only_held_out_images_matched_to_their_report() -> None:
    mapped = "mapped-sorted-native-order (view correspondence unverified)"
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        (root / "images").mkdir()
        (root / "manifest.json").write_text(json.dumps({"studies": {"per_study": [
            _ingested("CXR101_IM-1", mapped, 2), _ingested("CXR301_IM-1", mapped, 2),
            _ingested("CXR302_IM-2", "ambiguous: 3 native files vs 2 refs", 3),
        ]}}), encoding="utf-8")
        inputs = SimpleNamespace(spec=IU_XRAY, annotations=_tree(root / "data"),
                                 manifest=root / "manifest.json", images=root / "images")
        data = T.IUXray(inputs, with_vectors=False)

        # The index holds training reports only: no validation or test study.
        assert [s.record_id for s in data.train] == ["CXR101_IM-1", "CXR102_IM-2"]
        assert [s.record_id for s in data.usable] == ["CXR301_IM-1"]
        for image, message in (("CXR101_IM-1/0.png", "is a train image"),
                               ("CXR201_IM-1/0.png", "is a validation image"),
                               ("CXR302_IM-2/0.png", "ambiguous: 3 native files"),
                               ("CXR303_IM-3/0.png", "not in the image manifest"),
                               ("CXR999_IM-9/0.png", "not an IU-Xray image")):
            _raises(T.WorkflowError, lambda: data.held_out_case("n", image, "q", {}),
                    match=message)
        # A file of the original archive is refused for the same reasons as its copy.
        for native, ref in (("CXR101_IM-1-1001.png", "CXR101_IM-1/0.png"),
                            ("CXR302_IM-2-3001.png", "CXR302_IM-2/0.png")):
            assert data.known(Path("extracted") / native) == ref
            _raises(T.WorkflowError, lambda: T.own_case(data, Path("extracted") / native, "q"),
                    match="only test images" if "101" in native else "ambiguous")
        assert data.known(Path("photo.png")) is None
        # Its two questions with a clean answer are about one study, so no second case exists.
        _raises(T.WorkflowError, data.default_cases, match="too few published questions")


def test_download_resumes_and_a_wrong_file_is_deleted() -> None:
    content, asked = bytes(range(256)) * 40, []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.headers.get("Range"))
            start = int(asked[-1][6:-1]) if asked[-1] else 0
            self.send_response(206 if start else 200)
            self.end_headers()
            self.wfile.write(content[start:])

        def log_message(self, *args):
            pass

    web = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    try:
        pinned = M.PinnedFile("f.bin", f"http://127.0.0.1:{web.server_port}/f.bin", len(content),
                              hashlib.sha256(content).hexdigest())
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "f.bin.part").write_bytes(content[:1000])
            assert T.fetch(pinned, folder).read_bytes() == content
            assert asked == ["bytes=1000-"]
            wrong = dataclasses.replace(pinned, name="g.bin", sha256="0" * 64)
            _raises(T.WorkflowError, lambda: T.fetch(wrong, folder), match="damaged")
            assert not list(folder.glob("g.bin*"))
    finally:
        web.shutdown()
        web.server_close()
