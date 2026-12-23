"""Image + question workflow: what it must refuse, record, and never send to the model.

GATE: G-RETR. The encoder and the model server are stubs, so nothing here shows that
MedGemma works or answers well. Only a run on real files can show that. The IU-Xray part
uses the made-up annotation tree of ``test_iuxray_adapter`` and no real image.
"""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import functools
import hashlib
import importlib.util
import io
import json
import re
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

from app.settings import Settings
from m1.dataset import FAIRVLMED, IU_XRAY, CompatibilityError
from m1.embedding import rn50
from m1.inference import answer_case as A
from m1.inference import medgemma as M
from m1.inference.harness import NO_RAG
from m1.retrieval.adaptive import Policy, select
from m1.retrieval.context_selection import select_context
from m1.retrieval.numpy_backend import numpy_available
from m1.tests.s4_fixtures import sha, write_npy
from m1.tests.test_dataset_adapter import _record_npz
from m1.tests.test_iuxray_adapter import _tree
from tools import run_workflow as T
from tools.s4_prepare_p1 import APPROVED_CHECKPOINT_SHA256

GATE = "G-RETR"

#: Ten made-up scores: close together, with one clear drop after the third.
SCORES = [0.420, 0.419, 0.418, 0.405, 0.404, 0.403, 0.402, 0.401, 0.400, 0.399]
TWELVE = [*SCORES, 0.398, 0.397]  # for a search of ten that leaves some reports out


def _spec(dataset=FAIRVLMED, *, reports: int = 10, **retrieval):
    """The dataset's own spec with an index small enough to write by hand."""
    return dataclasses.replace(
        dataset,
        embedding=dataclasses.replace(dataset.embedding, dim=2, text_count=reports),
        retrieval=dataclasses.replace(dataset.retrieval, **{"k_store": 10, **retrieval}),
    )


@contextlib.contextmanager
def _stand_ins(module, **values):
    """Puts stand-ins into a module, and its own values back at the end."""
    real = {name: getattr(module, name) for name in values}
    try:
        for name, value in values.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in real.items():
            setattr(module, name, value)


class _Secret(str):
    """A text that fails the test if it is sent to the process that searches."""

    def __reduce_ex__(self, protocol):
        raise AssertionError(f"sent to the search: {str(self)}")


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
        self.text, self.broken, self.prompts, self.started = text, broken, [], False
        self.memory = SimpleNamespace(peaks={"model_server_peak": None})

    def __enter__(self):
        self.started = True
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


def _index(spec, scores=SCORES):
    vectors = [[s, (1 - s * s) ** 0.5] for s in scores]
    return A.ReportIndex(spec, [f"id-{i}" for i in range(len(scores))],
                         [f"report {i}" for i in range(len(scores))], vectors, "f" * 64)


def _run(*, server, drift=False, stored=(1.0, 0.0), spec=None,
         question="Is there <image> glaucoma?"):
    index = _index(spec or _spec())
    case = A.Case("case", _Image(), _Secret(question), "fundus image", stored_vector=stored,
                  source={"published_answer": _Secret("SECRET-ANSWER")})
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


def test_the_search_gets_neither_the_question_nor_the_answer() -> None:
    # Every run above fails if one of them is sent to the search (see _Secret). The search
    # needs no more than this, so nothing else can influence it.
    assert {field.name for field in dataclasses.fields(A.SearchInput)} == {
        "name", "image", "stored_vector", "leave_out"}
    index = _index(_spec())
    found = [A.retrieve(A.Case("case", _Image(), question, "fundus image",
                               source={"published_answer": answer}).for_search(),
                        _Encoder(index.vectors), index)
             for question, answer in (("Is there glaucoma?", "Yes"), ("Another question", "No"))]
    for result in found:
        del result["timings_s"]
    assert found[0] == found[1]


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
    found = A.retrieve(case.for_search(), _Encoder(index.vectors), index)
    top = found["candidates"][:4]
    assert [c["same_text_as"] for c in top] == [None, "id-0", None, None]
    assert [c["shown_as"] for c in top] == ["R1", None, "R2", None]
    server = _Server("Answer: No.\nEvidence: [R2].")
    assert A.generate(case, found, server)["cited_reports"] == {"R2": "id-2"}
    assert server.prompts[0].count("report 0") == 1


def test_a_copy_of_the_test_patients_words_is_never_retrieved() -> None:
    index = _index(_spec(reports=12), TWELVE)
    case = A.SearchInput("case", _Image(), None, {"id-1": "same note", "id-11": "same report"})
    found = A.retrieve(case, _Encoder(index.vectors), index)
    assert [c["report_id"] for c in found["candidates"]] == [f"id-{i}" for i in (0, *range(2, 11))]
    assert [c["shown_as"] for c in found["candidates"]][:3] == ["R1", "R2", None]
    assert [(x["report_id"], x["reason"], x["would_have_ranked"]) for x in found["left_out"]] == [
        ("id-1", "same note", 2), ("id-11", "same report", None)]
    # A name that is not in the index would be left out of nothing, without a word.
    unknown = dataclasses.replace(case, leave_out={"id-1": "same note", "id-99": "same note"})
    _raises(A.WorkflowError, lambda: A.retrieve(unknown, _Encoder(index.vectors), index),
            match="not in the index: id-99")


def test_an_empty_question_is_refused_by_the_harness() -> None:
    server = _Server()
    record = _run(server=server, question=" <image> ")
    assert record["status"] == "failed" and "empty question" in record["error"]["message"]
    assert not server.started  # loading the model takes minutes


# ------------------------------------------------------- the control: no retrieval
class _Untouchable:
    """Stands where a run without retrieval must not go: any use of it is an error."""

    def __getattribute__(self, name):
        raise AssertionError(f"used without retrieval: {name}")

    def __call__(self, *args, **kwargs):
        raise AssertionError("called without retrieval")


def _run_without_rag(server, question="Is there <image> glaucoma?"):
    case = A.Case("case", _Image(), question, "fundus image",
                  source={"published_answer": "SECRET-ANSWER"})
    nowhere = _Untouchable()
    with (tempfile.TemporaryDirectory() as folder,
          _stand_ins(A, ProcessPoolExecutor=nowhere, retrieve=nowhere, search_auto=nowhere)):
        (record,) = A.run_cases(
            [case], load_encoder=nowhere, index=nowhere, server=server, out_dir=Path(folder),
            label="A made-up test.", environment={}, say=lambda *_: None,
            condition=NO_RAG, spec=FAIRVLMED)
        saved = json.loads((Path(folder) / "case.json").read_text(encoding="utf-8"))
    assert saved == json.loads(json.dumps(record))
    return saved


def test_without_rag_the_request_has_no_evidence_and_the_prompt_no_report() -> None:
    case = A.Case("case", _Image(), "Is there <image> glaucoma?", "fundus image")
    request = A.build_request(case, None, NO_RAG)
    assert (request.condition, request.packet) == ("no_rag", None)
    # Neither condition can slip into the other: the harness refuses both mix-ups.
    index = _index(_spec())
    found = A.retrieve(case.for_search(), _Encoder(index.vectors), index)
    _raises(A.InferenceError, lambda: A.build_request(case, found, NO_RAG),
            match="must not carry evidence")
    _raises(A.InferenceError, lambda: A.build_request(case, None),
            match="without an evidence packet")

    prompt = A.build_prompt(request, case.image_kind)
    assert "with a fundus image and" in prompt and "\nQuestion: Is there glaucoma?\n" in prompt
    assert "only on what is visible" in prompt and "cannot establish the answer" in prompt
    form = [p.partition("Reply in exactly this form:\n")[2].splitlines()
            for p in (prompt, A.build_prompt(A.build_request(case, found), case.image_kind))]
    assert form[0][:2] == form[1][:2] and len(form[0]) == len(form[1]) == 3
    assert form[0][2] == "Evidence: No reference reports were supplied."
    # That sentence is the only word about reports. Nothing points to evidence or a citation.
    rest = prompt.removesuffix(form[0][2])
    assert not re.search(r"report|reference|retriev|evidence|patient|R\d", rest, re.I), rest


def test_without_rag_no_encoder_index_or_search_is_used() -> None:
    server = _Server("Answer: Cannot be determined.\nImage: Dark.\nEvidence: As [R1] says.")
    record = _run_without_rag(server)
    assert (record["condition"], record["status"], record["stage"]) == (NO_RAG, "answered", "done")
    assert record["retrieval"] is None and record["memory_mib"]["retrieval_process_peak"] is None
    assert record["dataset"]["dataset_id"] == "fairvlmed"
    assert record["generation"]["direct_answer"] == "Cannot be determined."
    assert server.prompts == [record["generation"]["prompt"]] == [A.IMAGE_ONLY_PROMPT.format(
        image_kind="fundus image", question="Is there glaucoma?")]
    assert "SECRET" not in server.prompts[0]
    # A citation can only be made up here, so it is listed as such.
    assert record["generation"]["cited_reports"] == {}
    assert record["generation"]["citations_to_missing_reports"] == ["R1"]
    assert _run(server=_Server())["condition"] == "rag"


def test_without_rag_failures_are_recorded_as_with_it() -> None:
    server = _Server()
    record = _run_without_rag(server, question=" <image> ")
    assert (record["status"], record["stage"]) == ("failed", "generation")
    assert "empty question" in record["error"]["message"] and not server.started
    record = _run_without_rag(_Server(broken=True))
    assert (record["status"], record["generation"]) == ("failed", None)
    assert "did not load" in record["error"]["message"]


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


def _tool(*argv) -> tuple[int, str]:
    """Runs the tool in this process; returns its exit code and output."""
    out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    with contextlib.redirect_stdout(out):
        code = T.main(argv)
    out.flush()
    return code, out.buffer.getvalue().decode("utf-8")


def _pinned(path: Path, content: str) -> M.PinnedFile:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode())  # as bytes: Windows must not add \r
    return M.PinnedFile(path.name, "", path.stat().st_size, sha(path))


@contextlib.contextmanager
def _small_fairvlmed(root: Path, server):
    """Four made-up records with all that a run without retrieval needs, and an image vector
    file that does not fit them. The stand-ins make them the approved ones."""
    data, nowhere = root / "data", _Untouchable()
    pictures = {1: "08003", 1804: "08872"}
    splits = {"00001": "train", "07001": "validation", **dict.fromkeys(pictures.values(), "test")}
    (data / "annotations").mkdir(parents=True)
    with open(data / "annotations" / "data_summary.csv", "w", newline="") as handle:
        csv.writer(handle).writerows([("filename", "use", "note", "gpt4_summary"), *(
            (f"data_{n}.npz", split, "SECRET note", "SECRET report")
            for n, split in splits.items())])
    records = _pinned(data / "records.json", json.dumps([
        {"filename": f"data_{n}.npz", "split": split, "path": f"data_{n}.npz"}
        for n, split in splits.items()]))
    for n in pictures.values():
        _record_npz(data / f"data_{n}.npz", image=True)
    write_npy(data / "embeddings.npy", [[1.0]] * 3)
    questions = _pinned(
        root / "vendor/upstream/data/test/vqa" / T.QUESTIONS.name, "".join(json.dumps({
            "question_id": number, "question": "Is there glaucoma?\n<image>",
            "answer": "SECRET answer", "image": f"slo_fundus_{n}.jpg", "report": "SECRET report",
        }) + "\n" for number, n in pictures.items()))
    models = {name: _pinned(root / M.MODEL_DIR / f"{name}.gguf", name)
              for name in ("MODEL_FILE", "PROJECTOR_FILE")}
    _pinned(root / "llama-server", "program")
    settings = Settings(dataset_root=str(data), records_path=str(data / "records.json"),
                        embeddings_path=str(data / "embeddings.npy"))
    picture = {} if importlib.util.find_spec("PIL") else {"picture": lambda self, record: _Image()}
    with (_stand_ins(T, load_settings=lambda: settings, RECORDS=root / "runs", QUESTIONS=questions,
                     APPROVED_RECORDS_SHA256=records.sha256, server_version=lambda path: "made up",
                     encoder_loader=nowhere, read_table=nowhere, read_train_texts=nowhere,
                     report_vectors_sha256=nowhere, ReportIndex=nowhere, search_auto=nowhere),
          _stand_ins(M, LlamaServer=lambda *args, **kwargs: server, **models),
          _stand_ins(T.FairVLMed, **picture)):
        yield functools.partial(_tool, "run", "--project", str(root), "--models", str(root),
                                "--server", str(root / "llama-server"))


def test_the_tool_answers_both_questions_without_any_retrieval_file() -> None:
    server = _Server("Answer: No.\nImage: Round.\nEvidence: No reference reports were supplied.")
    server.memory = M.MemoryWatch()
    with (tempfile.TemporaryDirectory() as name, _small_fairvlmed(Path(name), server) as run):
        code, output = run("--no-rag")
        assert code == 0 and "2 of 2 questions answered" in output, output
        files = sorted((Path(name) / "runs").rglob("*.json"))
        assert [path.name for path in files] == ["question-1.json", "question-1804.json"]
        for path, prompt, picture in zip(files, server.prompts, ("data_08003", "data_08872")):
            record = json.loads(path.read_text(encoding="utf-8"))
            assert (record["condition"], record["retrieval"]) == (NO_RAG, None)
            assert record["case"]["source"]["image_file"].endswith(f"{picture}.npz")
            assert record["case"]["source"]["split"] == "test"
            assert record["generation"]["prompt"] == prompt and "SECRET" not in prompt
            assert not re.search("SECRET (note|report)", json.dumps(record))
        # Neither looked for nor named: the encoder, its code, the vectors.
        assert not re.search("MISSING|RN50|OpenCLIP|vectors|retrieval [^:]*None", output), output
        assert output.count("Without retrieval: the model got the image and the question") == 2

        # With retrieval, the same files are still refused.
        code, output = run("--rn50", str(Path(name) / "none"))
        assert code == 2 and "STOPPED: missing: report vectors, RN50 weights" in output, output
        # The image list and the table are checked without retrieval, too.
        with _stand_ins(T, APPROVED_RECORDS_SHA256="0" * 64):
            code, output = run("--no-rag")
            assert code == 2 and "not the approved image list" in output, output
        table = Path(name) / "data" / "annotations" / "data_summary.csv"
        table.write_text(table.read_text().replace("data_00001.npz,train", "data_00001.npz,test"))
        code, output = run("--no-rag")
        assert code == 2 and "neither source is allowed to win silently" in output, output
        assert len(server.prompts) == 2


def test_no_rag_is_refused_where_it_does_not_work() -> None:
    for argv, reason in ((("run", "--dataset", "iu-xray"), "works with fairvlmed only"),
                         (("check",), "goes with run, not with check"),
                         (("index", "--dataset", "iu-xray"), "goes with run, not with index"),
                         (("download",), "goes with run, not with download")):
        code, output = _tool(*argv, "--no-rag")
        assert code == 2 and f"STOPPED: --no-rag {reason}" in output, output
        assert "found" not in output and "MISSING" not in output  # before any file is looked for


# ----------------------------------------------------- overlap with the training data
#: Made-up sentences: no text here is from a dataset.
SENTENCE = "The visitor, a 70 year old tall man, came by train and liked the garden."


def test_two_texts_overlap_by_their_words_in_order() -> None:
    def overlap(one: str, other: str):
        found = T.text_overlap(T.words(one), T.words(other))
        assert found == T.text_overlap(T.words(other), T.words(one)), "depends on the order"
        return found

    assert overlap(SENTENCE, " the VISITOR a 70-year-old\ntall man came by train; and liked "
                             "the garden") == (T.IDENTICAL, 1.0)
    assert overlap(SENTENCE, f"Noted on Monday. {SENTENCE} He will return.") == (T.INSIDE, 1.0)
    kind, share = overlap(SENTENCE, SENTENCE.replace("70", "71") + " He will return.")
    assert kind == T.NEAR and share == 14 / 15
    assert overlap(SENTENCE, "A short woman went home by bus and never saw the sea again.") is None
    assert overlap(SENTENCE, " ".join(reversed(SENTENCE.split()))) is None
    assert overlap("No news.", "no news") == (T.IDENTICAL, 1.0)
    assert overlap("No news.", "There was no news today.") is None  # too short to mean anything
    assert overlap("", "") is None and overlap(SENTENCE, "") is None


class _Picture(str):
    size = (1, 1)


def _patients() -> T.FairVLMed:
    """Made-up patients around the test patient ``own``. Its report is about the garden."""
    data = T.FairVLMed.__new__(T.FairVLMed)
    another = SENTENCE.replace("70", "71")
    rows = {  # split, note, report, age, language
        "same": ("train", SENTENCE.upper(), "Nothing alike.", "70.2", "other"),
        "longer": ("train", f"{SENTENCE} He will return.", "", "70.9", "english"),
        "crossed": ("train", "", SENTENCE, "44.0", "english"),
        "like": ("train", another.replace("tall", "small"), "Nothing alike.", "70.9", "english"),
        "older": ("train", another, "Nothing alike.", "71.0", "english"),
        "alien": ("train", "A short woman went home by bus and never saw the sea again.", "",
                  "70.5", "english"),
        "kept-back": ("validation", SENTENCE, SENTENCE, "70.5", "english"),
        "own": ("test", SENTENCE, "He liked the garden and will come again by train in May.",
                "70.5", "english"),
        "silent": ("test", "", "", "70.5", "english"),
    }
    data.records = {name: SimpleNamespace(filename=name, row=row, split=split, path=Path(name))
                    for row, (name, (split, *_)) in enumerate(rows.items())}
    data.table = {
        name: {"filename": name, "use": split, "note": note, "gpt4_summary": report, "age": age,
               "gender": "male", "race": "", "ethnicity": "", "language": language}
        for name, (split, note, report, age, language) in rows.items()}
    data.image_vectors = [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8], [0.8, 0.6], [0.6, 0.8], [0.0, 1.0],
                          [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    data.inputs = SimpleNamespace(spec=FAIRVLMED)
    data.index = SimpleNamespace(report_ids=list(data.training))
    data.picture = lambda record: _Picture(record.filename)
    data.explorer = SimpleNamespace(adapter=SimpleNamespace(read_label=lambda path: None))
    return data


def test_every_overlap_with_a_training_text_gets_a_decision() -> None:
    data = _patients()
    found = {x["record"]: x for x in data.text_overlaps("own")}
    assert {name: (x["overlap"], x["decision"]) for name, x in found.items()} == {
        "same": (T.IDENTICAL, T.EXCLUDED), "longer": (T.INSIDE, T.EXCLUDED),
        "crossed": (T.IDENTICAL, T.EXCLUDED),  # a training report like the patient's note
        "like": (T.NEAR, T.EXCLUDED),          # same age in years, sex, race and ethnicity
        "older": (T.NEAR, T.REPORTED)}         # another age: somebody else
    assert found["same"]["differs_in"] == ["age", "language"]
    assert found["crossed"]["reason"].startswith("its report against the test patient's clinical")
    assert "another age" in found["older"]["reason"] and "same age" in found["like"]["reason"]
    assert SENTENCE not in json.dumps(found["same"])  # notes are compared, never written down
    assert data.text_overlaps("silent") == []

    # The excluded ones, and no others, are what the search leaves out.
    with _stand_ins(T, sha256_file=lambda path: "hash"):
        case = data.held_out_case("n", "own", "q", {})
        assert not data.held_out_case("n", "own", "q", {}, searched=False).leave_out
    assert set(case.leave_out) == {"same", "longer", "crossed", "like"}


def test_the_whole_training_split_is_compared_with_each_test_patient() -> None:
    data, given = _patients(), []

    def compare(own, others):
        given.extend((str(picture), name) for name, picture in others)
        return [{"identical": ["older"], "near_identical": ["alien"]} for _ in own]

    data.index.report_ids.append("silent")  # as if a test record were searched
    with (_stand_ins(T, compare_pictures=compare, sha256_file=lambda path: "hash"),
          contextlib.redirect_stdout(io.StringIO())):
        own, silent = data.leakage([data.held_out_case(name, name, "q", {})
                                    for name in ("own", "silent")])
    assert given == [(name, name) for name in data.training] and len(given) == 6
    assert [(x["record"], x["overlap"], x["decision"]) for x in own["affected_records"][:2]] == [
        ("older", "identical picture", T.UNUSABLE), ("alien", "near-identical picture", T.UNUSABLE)]
    assert {x["record"] for x in own["affected_records"][2:]} == {
        "same", "longer", "crossed", "like", "older"}
    assert next(iter(own["pictures"]["closest_by_stored_vector"])) == "same"
    assert own["texts"] == {"compared_with": {"clinical note": 5, "report": 4}, "empty": [],
                            "training_patients_of_same_age_sex_race_ethnicity": 4}
    assert silent["texts"]["empty"] == ["clinical note", "report"]
    assert [x["among_the_searched_reports"] for x in (own, silent)] == [False, True]


def test_a_picture_is_recognised_by_its_content() -> None:
    if not (numpy_available() and importlib.util.find_spec("PIL")):
        return  # pictures are compared only where these exist; the rest is tested above
    import numpy
    from PIL import Image

    def made_up(seed: int):
        spots = numpy.random.default_rng(seed).integers(0, 200, (42, 32), numpy.uint8)
        return Image.fromarray(spots).resize((512, 664), Image.BICUBIC)

    own, other = made_up(1), made_up(2)
    training = [("a", made_up(3)), ("b", own.copy()), ("c", T.altered(own)), ("d", other)]
    first, second = T.compare_pictures([own, made_up(4)], training)
    assert (first["identical"], first["near_identical"]) == (["b"], ["c"])
    assert first["most_alike"]["b"] > 0.999 > first["most_alike"]["c"] >= T.SAME_PICTURE
    assert max(first["most_alike"]["a"], first["most_alike"]["d"]) < 0.3
    assert (second["identical"], second["near_identical"]) == ([], [])
    assert second["compared_with"] == 4 and second["altered_copy_of_itself"] >= T.SAME_PICTURE
    # Without a pattern a changed copy cannot be noticed, and the check must be told so.
    (blank,) = T.compare_pictures([Image.new("L", (512, 664), 9)], training)
    assert blank["altered_copy_of_itself"] < T.SAME_PICTURE


def test_a_table_without_the_notes_is_refused() -> None:
    with tempfile.TemporaryDirectory() as name:
        path = Path(name) / "table.csv"
        path.write_text("\ufefffilename,note,age\r\nx.npz,\"one,\ntwo\",7\r\n", encoding="utf-8")
        assert T.read_table(path, ("note", "age"))["x.npz"]["note"] == "one,\ntwo"
        _raises(T.WorkflowError, lambda: T.read_table(path, ("note", "race")),
                match="no column race")


def test_report_vectors_need_a_manifest_only_if_there_is_one_to_contradict_them() -> None:
    with tempfile.TemporaryDirectory() as name:
        vectors, manifest = Path(name) / "text_embeddings.npy", Path(name) / "manifest.json"
        vectors.write_bytes(b"vectors")
        own = hashlib.sha256(b"vectors").hexdigest()
        digest, note = T.report_vectors_sha256(vectors)
        assert digest == own and "not found" in note
        manifest.write_text(json.dumps({"config": {"model": "RN50"}, "status": "COMPLETE"}))
        digest, note = T.report_vectors_sha256(vectors)  # the image vectors' manifest
        assert digest == own and "no schema id" in note
        manifest.write_text(json.dumps({
            "schema": T.TEXT_MANIFEST_SCHEMA, "payload": {"file_sha256": "a" * 64},
            "model": {"checkpoint_sha256": "b" * 64}, "provenance": {}}))
        assert T.report_vectors_sha256(vectors) == ("a" * 64, None)


class _CheckData:
    """Stands in for a dataset in the check command. Class values set what is wrong."""

    label, summary, notes = "A made-up test.", "made-up records", ["a note"]
    leak_rule, leak_limits = "a rule", ["This proves nothing about the rest."]
    stored, same_picture, searched, itself, empty = [1.0, 0.0], [], False, 0.9, []
    excluded = ("id-7",)

    def __init__(self, inputs) -> None:
        self.index = _index(inputs.spec, TWELVE)

    def _case(self, name, **source):
        return A.Case(name, _Image(), "Is there <image> glaucoma?", "fundus image",
                      source={"image_file": f"{name}.npz", **source}, stored_vector=self.stored,
                      leave_out={"id-7": "identical text"})

    def default_cases(self):
        return [self._case("question-1", question_id=1)]

    def spot_checks(self):
        return [self._case("question-1"), self._case("other")]

    def leakage(self, cases):
        text = {"reason": "its note", "differs_in": ["age"], "report": "A  report.",
                "shared_words": 1.0}
        return [{
            "case": case.name, "record": f"{case.name}.npz",
            "among_the_searched_reports": self.searched,
            "pictures": {"compared_with": 12, "same_from": 0.4, "most_alike": {"id-5": 0.2},
                         "altered_copy_of_itself": self.itself},
            "texts": {"compared_with": {"note": 12}, "empty": self.empty},
            "affected_records": [
                *({"record": record, "overlap": "identical picture", "decision": T.UNUSABLE}
                  for record in self.same_picture),
                *({"record": record, "overlap": T.IDENTICAL, "decision": T.EXCLUDED, **text}
                  for record in self.excluded),
                *({"record": record, "overlap": T.NEAR, "decision": T.REPORTED, **text}
                  for record in ("id-1", "id-3", "id-11"))],
        } for case in cases]


def _retrieve(case, *args, **kwargs):
    assert type(case) is A.SearchInput, "the search was given the whole case"
    return A.retrieve(case, *args, **kwargs)


def _check(*argv, drift=False, retrieve=_retrieve, **data):
    """Runs the check command on made-up data; returns exit code, output and record."""
    spec, stand_ins = _spec(reports=12), {"retrieve": retrieve}
    if data or drift or not argv:
        stand_ins |= {
            "Inputs": lambda args: SimpleNamespace(
                spec=spec, found={}, missing=["MedGemma model"], missing_data=(), project=Path("p"),
                require=lambda names: None, annotations="table", rn50="weights",
                open_clip_src="open_clip"),
            "DATASETS": {spec.dataset_id: type("Data", (_CheckData,), data)},
            "encoder_loader": lambda inputs: functools.partial(
                _Encoder, _index(spec, TWELVE).vectors, drift=drift),
            "other_transforms": lambda encoder, case: {"resize squash, bicubic": 0.5}}
    with tempfile.TemporaryDirectory() as name:
        out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        with (_stand_ins(T, RECORDS=Path(name) / "records", **stand_ins),
              contextlib.redirect_stdout(out)):
            code = T.main(["check", "--project", str(Path(name) / "project"),
                           "--models", str(Path(name) / "models"), *argv])
        out.flush()
        (path,) = (file for file in Path(name).rglob("*") if file.is_file())
        assert path.match("records/*/check.json"), f"written elsewhere: {path}"
        return (code, out.buffer.getvalue().decode("utf-8"),
                json.loads(path.read_text(encoding="utf-8")))


def test_the_check_passes_without_the_model_and_shows_what_was_retrieved() -> None:
    code, output, record = _check()
    assert (code, record["status"], record["error"]) == (0, "passed", None)
    assert record["encoder_on_images"]["agreement"] == {"question-1.npz": 1.0, "other.npz": 1.0}
    (found,) = record["retrieval"]
    assert [c["report_id"] for c in found["candidates"]][:2] == ["id-0", "id-1"]
    assert found["selection"]["kept"] == 3
    for shown in ("Kept 3 of 10", "0.4200  id-0  kept as [R1], gap 0.100", "report 0",
                  "0.4180  id-2  kept as [R3], gap 1.300", "0.4050  id-3  not kept",
                  "Left out: id-7, score 0.4010, would have been number 8",
                  "not needed for this: MedGemma model"):
        assert shown in output, f"{shown!r} is not in:\n{output}"
    assert record["seconds"] > 0 and all(step["seconds"] >= 0 for step in record["steps"])
    assert set(record["steps"][0]) == {"step", "seconds", "peak_memory_mib_so_far"}


def test_the_check_shows_and_saves_each_overlap_its_decision_and_the_limits() -> None:
    _, output, record = _check()
    output = " ".join(output.split())
    for shown in ("question-1: question-1.npz is a test record and not among the 12 searched",
                  "compared with 12 training pictures, whatever their names. It is none of them. "
                  "Highest likeness 0.20 (id-5); from 0.4 on",
                  "Records excluded from its search: 1. Records reported only: 3",
                  "excluded question-1: id-7, identical text: its note. Differs in age. Its report "
                  "says: A report.", "reported question-1: a near-identical text about a patient",
                  "is in 3 records, such as id-1", "limit This proves nothing about the rest.",
                  "none of its 1 excluded records is among the 10 reports found",
                  "2 of its 3 records with a near-identical text are among the reports found: "
                  "id-1 (kept as R2), id-3 (not kept)",
                  "PASSED, with the limits listed above"):
        assert shown in output, f"{shown!r} is not in:\n{output}"
    leaks = record["leakage"]
    assert [(x["record"], x["overlap"], x["decision"])
            for x in leaks["questions"][0]["affected_records"]] == [
        ("id-7", "identical text", "excluded"),
        *((name, "near-identical text", "reported only") for name in ("id-1", "id-3", "id-11"))]
    assert (leaks["rule"], leaks["limitations"]) == ("a rule", _CheckData.leak_limits)
    assert leaks["given_to_the_search"] == ["name", "image", "stored_vector", "leave_out"]
    assert "id-7" not in [c["report_id"] for c in record["retrieval"][0]["candidates"]]
    assert record["retrieval"][0]["found_though_near_identical"] == ["id-1", "id-3"]
    for dataset in (T.FairVLMed, T.IUXray):  # what every real check says about itself
        assert "not prove" in dataset.leak_limits[0]
    # Without an exclusion there is nothing to confirm, so nothing may look like a passed test.
    _, output, _ = _check(excluded=())
    assert "note question-1: no record was excluded from its search" in " ".join(output.split())


def test_the_check_fails_on_a_leak() -> None:
    def ignore_the_exclusions(case, *args, **kwargs):
        return A.retrieve(dataclasses.replace(case, leave_out={}), *args, **kwargs)

    for wrong, shown in (
            ({"same_picture": ["data_00001.npz"]}, "also a training picture: data_00001.npz"),
            ({"searched": True}, "ALSO among the 12 searched reports"),
            ({"itself": 0.3}, "so it would NOT be noticed"),
            ({"empty": ["clinical note"]}, "has no clinical note of this patient"),
            ({"retrieve": ignore_the_exclusions}, "excluded, but found by the search: id-7")):
        code, output, record = _check(**wrong)
        assert (code, record["status"]) == (2, "failed"), wrong
        assert "FAILED: 1 finding" in output and shown in " ".join(output.split()), output


def test_the_check_fails_on_a_wrong_encoder_or_shuffled_reports() -> None:
    code, output, record = _check(stored=[0.9, 0.4359])
    assert (code, record["status"]) == (2, "failed") and "retrieval" not in record
    assert "of 0 of 2 held-out images" in output and "resize squash, bicubic" in output
    code, output, record = _check(drift=True)
    assert (code, record["status"]) == (2, "failed") and "retrieval" not in record
    assert "s4_extract_text.py" in output


def test_a_check_that_stops_says_why_in_its_output_and_its_record() -> None:
    code, output, record = _check("--dataset", "fairvlmed", "--annotations", "absent.csv")
    assert (code, record["status"]) == (2, "stopped")
    assert "STOPPED: missing: report texts" in output
    assert "report texts" in record["error"]["message"] and record["steps"]

    def broken(self, inputs):
        raise KeyError("surprise")

    code, output, record = _check(__init__=broken)
    assert (code, record["status"], record["error"]["type"]) == (2, "stopped", "KeyError")
    assert "unexpected error" in output and "Traceback" in output


def _ingested(study: str, mapping: str, files: int) -> dict:
    """One study as ``tools/iu_ingest.py`` lists it."""
    refs = [f"{study}/0.png", f"{study}/1.png"]
    return {"study_id": study, "mapping": mapping, "refs": refs,
            "native_files": [f"{study}-{n + 1}001.png" for n in range(files)],
            "derived_sha256": {ref: f"hash of {ref}" for ref in refs}}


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
        # The same picture file in another, training examination is a leak.
        data.index = SimpleNamespace(report_ids=[s.record_id for s in data.train])
        for ref, leaks in (("CXR101_IM-1/1.png", True), ("CXR301_IM-1/0.png", False)):
            (leak,) = data.leakage([A.Case("n", None, "q", "X-ray", source={
                "study": "CXR301_IM-1", "image_file_sha256": f"hash of {ref}"})])
            assert [x["record"] for x in leak["affected_records"]] == [ref] * leaks
            assert leak["pictures"] == {"compared_with": 2}
            assert not leak["among_the_searched_reports"]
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
