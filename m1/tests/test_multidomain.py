"""The four-domain pipeline: what it stores, keeps apart, finds, asks and scores.

GATE: G-MULTI. The encoder here reads colours and colour words, and the language model is
``fake_llama_server``. So these tests show that the parts work together and refuse what
they should. They show nothing about how well a real encoder or Qwen3-VL does.
Tests that need NumPy, Pillow, FAISS or FastAPI are left out where those are missing.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import functools
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from m1.multidomain import acquire as Q
from m1.multidomain import evaluate as E
from m1.multidomain import generate as G
from m1.multidomain import preference as P
from m1.multidomain import retrieve as R
from m1.multidomain import splits as S
from m1.multidomain.adapters import ADAPTERS, pmc_ids
from m1.multidomain.schema import (
    DOMAINS, MultiDomainError, SchemaError, UnifiedRecord, embedding_text, validate_records,
    write_json,
)

GATE = "G-MULTI"
COLOURS = {"radiology": (200, 40, 40), "ophthalmology": (40, 200, 40),
           "pathology": (40, 40, 200), "dermatology": (190, 190, 30)}


def needs(*modules):
    """Leave a test out, visibly, where an optional library is missing."""
    def wrap(test):
        @functools.wraps(test)
        def run():
            if missing := [m for m in modules if not importlib.util.find_spec(m)]:
                print(f"  NOT RUN  {test.__name__}: {', '.join(missing)} not installed")
                return
            test()
        return run
    return wrap


def refuses(kind, action, *words):
    try:
        action()
    except kind as exc:
        assert all(w in str(exc) for w in words), f"unexpected message: {exc}"
        return
    raise AssertionError(f"{kind.__name__} was not raised")


@contextlib.contextmanager
def swapped(owner, **values):
    old = {k: getattr(owner, k) for k in values}
    try:
        for k, v in values.items():
            setattr(owner, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(owner, k, v)


def record(n=1, **changes):
    values = {
        "record_id": f"d/{n}", "domain": "radiology", "dataset": "d", "image_path": f"i/{n}.png",
        "original_text": f"report {n}", "text_type": "clinical_report", "labels": (),
        "source_id": str(n), "split": "train", "license": "CC BY 4.0",
        "image_checksum": hashlib.sha256(str(n).encode()).hexdigest(),
        "metadata_provenance": {"text": "test"}}
    return UnifiedRecord(**{**values, **changes})


# ------------------------------------------------------------------------- records
def test_record_round_trip_keeps_missing_ids_null() -> None:
    raw = record().to_dict()
    assert raw["patient_id"] is None and raw["article_id"] is None
    assert UnifiedRecord.from_dict(json.loads(json.dumps(raw))) == record()


def test_record_validation_names_every_problem() -> None:
    bad = {"domain": "cardiology", "text_type": "essay", "split": "dev", "license": " ",
           "image_checksum": "x", "image_path": "../secret.png", "patient_id": "",
           "original_text": "", "labels": ("a", "a"), "metadata_provenance": {}}
    for field, value in bad.items():
        refuses(SchemaError, lambda: UnifiedRecord.from_dict(record(**{field: value}).to_dict()))
    refuses(SchemaError, lambda: UnifiedRecord.from_dict({**record().to_dict(), "age": 3}), "age")
    refuses(SchemaError, lambda: UnifiedRecord.from_dict(
        record(text_type="diagnostic_label").to_dict()), "label")
    with tempfile.TemporaryDirectory() as folder:
        found = validate_records([record(), record()], Path(folder))
    assert any("used twice" in p for p in found) and any("missing" in p for p in found)


def test_only_a_bare_label_is_put_into_a_template() -> None:
    assert embedding_text(record(original_text=" two \n words ")) == "two words"
    label = record(domain="dermatology", text_type="diagnostic_label", labels=("melanoma",),
                   original_text="melanoma", diagnosis="melanoma")
    assert embedding_text(label) == "dermatoscopic image, recorded label: melanoma"
    assert label.original_text == "melanoma"


def test_article_ids_come_from_the_file_name() -> None:
    assert pmc_ids("PMC212319_Fig3_4.jpg")[0] == "PMC212319"
    refuses(MultiDomainError, lambda: pmc_ids("14633.jpg"))


# ------------------------------------------------------------------------- leakage
def test_a_patient_article_or_twin_image_never_crosses_splits() -> None:
    records = [record(n, patient_id=f"p{n // 3}", article_id=f"a{n // 7}",
                      diagnosis="ab"[n % 2]) for n in range(200)]
    linked = [("d/0", "d/199", 0.9)]
    groups = S.group_records(records, linked)
    divided = S.with_split(records, S.assign_splits(records, groups, seed=1))
    assert groups["d/0"] == groups["d/199"]
    assert {r.split for r in divided} == {"train", "val", "test"}
    for field in ("patient_id", "article_id"):
        for value in {getattr(r, field) for r in divided}:
            assert len({r.split for r in divided if getattr(r, field) == value}) == 1
    assert next(r for r in divided if r.record_id == "d/0").split == divided[199].split
    assert divided == S.with_split(records, S.assign_splits(records, groups, seed=1))
    manifest = S.split_manifest("d", divided, groups, method="test", seed=1, linked=linked)
    assert S.leakage(divided, manifest) == []


def test_leakage_is_found_in_each_form() -> None:
    clean = [record(1, patient_id="p"), record(2, split="test", patient_id="q")]
    groups = S.group_records(clean)
    manifest = S.split_manifest("d", clean, groups, method="t", seed=1)
    cases = {
        "patient_id": [clean[0], dataclasses.replace(clean[1], patient_id="p")],
        "image": [clean[0], dataclasses.replace(clean[1],
                                                image_checksum=clean[0].image_checksum)],
        "manifest says": [dataclasses.replace(clean[0], split="val"), clean[1]],
        "not in the split manifest": [*clean, record(3)]}
    for words, records in cases.items():
        refuses(S.LeakageError, lambda: S.require_no_leakage(records, manifest), words)
    refuses(S.LeakageError, lambda: S.require_no_leakage(
        clean, {**manifest, "seed": 2}), "digest")


def test_published_splits_lose_the_training_side_of_a_tie() -> None:
    records = [record(1, patient_id="p"), record(2, patient_id="p", split="test"), record(3)]
    aside = S.quarantine(records, S.group_records(records))
    assert set(aside) == {"d/1"}


# ------------------------------------------------------------- pictures and folders
def picture(domain, n):
    """Coarse random blocks in the domain's colour: every ``n`` has its own outline."""
    import numpy
    from PIL import Image

    noise = numpy.random.default_rng([DOMAINS.index(domain), n]).integers(-38, 38, (20, 16, 1))
    blocks = numpy.clip(numpy.array(COLOURS[domain]) + noise, 0, 255).astype("uint8")
    return Image.fromarray(blocks).resize((160, 200), Image.BICUBIC)


@needs("numpy", "PIL")
def test_near_duplicates_are_found_and_different_pictures_are_not() -> None:
    from PIL import Image, ImageEnhance

    from m1.multidomain.images import near_duplicates, outline

    one = picture("pathology", 1)
    buffer = io.BytesIO()
    ImageEnhance.Brightness(one).enhance(1.2).save(buffer, "JPEG", quality=60)
    twins = {"a": one, "b": Image.open(buffer), "c": picture("pathology", 2)}
    pairs = near_duplicates({k: outline(v) for k, v in twins.items()})
    assert [p[:2] for p in pairs] == [("a", "b")]


@needs("numpy", "PIL")
def test_diffusion_noise_is_repeatable_and_grows() -> None:
    import numpy

    from m1.multidomain.images import diffusion_noise

    image = picture("radiology", 1)
    away = [numpy.abs(numpy.asarray(diffusion_noise(image, step=s, seed=1), int)
                      - numpy.asarray(image, int)).mean() for s in (0, 200, 900)]
    assert away[0] < 5 < away[1] < away[2]
    assert diffusion_noise(image, step=500, seed=1).tobytes() \
        == diffusion_noise(image, step=500, seed=1).tobytes()


class Colours:
    """Adapters over ``<root>/<n>.png``; labels only for the last two domains."""

    splits, max_per_group, substitute = "grouped", None, True

    def __init__(self, domain):
        self.domain, self.dataset = domain, f"colours-{domain}"

    def __call__(self):
        return self

    def rows(self, root):
        for path in sorted(Path(root).glob("*.png"), key=lambda p: int(p.stem)):
            n = int(path.stem)
            label = "alpha lesion" if n % 2 else "beta lesion"
            bare = self.domain in ("pathology", "dermatology")
            yield {
                "source_id": path.stem, "image_path": path.name, "diagnosis": label,
                "labels": (label,), "patient_id": f"p{n // 2 * 2 + n % 2}", "license": "CC0",
                "original_text": label if bare else f"{self.domain} report {n}: {label}",
                "text_type": "diagnostic_label" if bare else "clinical_report",
                "metadata_provenance": {"text": "made for a test"}}


class ColourEncoder:
    """Colour of an image and colour of a domain's word: a real shared space, by hand."""

    opened = 0

    def __init__(self, name="colour", **_):
        from m1.multidomain.encoders import EncoderInfo

        ColourEncoder.opened += 1
        self.info = EncoderInfo(name, "none", "0" * 64, 5, 8, "mean colour", 100.0, "test",
                                "general", "cpu", "float32", {})

    def _unit(self, rows):
        import numpy

        rows = numpy.asarray(rows, numpy.float32)
        return rows / numpy.linalg.norm(rows, axis=1, keepdims=True)

    def encode_images(self, images):
        import numpy

        return self._unit([[*numpy.asarray(i, float).mean((0, 1)) - 90, 20,
                            numpy.asarray(i, float)[0, 0, 0] / 40] for i in images])

    def encode_texts(self, texts):
        def colour(text):
            kinds = {"radiology": "radiology", "ophthalmology": "ophthalmology",
                     "histopathology": "pathology", "dermatoscopic": "dermatology"}
            domain = next((d for w, d in kinds.items() if w in text), None)
            return [*(c - 90 for c in COLOURS[domain]), 20, len(text) / 20] if domain \
                else [0, 0, 0, 1, 0]
        return self._unit([colour(t) for t in texts])

    def count_cut(self, texts):
        return sum(len(t.split()) > self.info.context_tokens for t in texts)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        ColourEncoder.opened -= 1


@contextlib.contextmanager
def project(count=24, build=True):
    """Four small datasets on disk, and a project whose encoder is :class:`ColourEncoder`."""
    from m1.multidomain.project import Config, Project

    class Small(Project):
        def load_encoder(self, **options):
            return ColourEncoder(self.encoder_name)

    datasets = {f"colours-{d}": Colours(d) for d in DOMAINS}
    ADAPTERS.update(datasets)
    try:
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            for d in DOMAINS:
                (home / "raw" / d).mkdir(parents=True)
                for n in range(count):
                    picture(d, n).save(home / "raw" / d / f"{n}.png")
            config = Config(home, "colour", {d: (f"colours-{d}",) for d in DOMAINS},
                            {f"colours-{d}": {"root": str(home / "raw" / d)} for d in DOMAINS})
            made = Small(config, say=lambda _: None)
            for name in made.datasets():
                made.prepare(name, limit=100, seed=1)
            if build:
                made.embed(batch_size=5)
                made.index()
            yield made
    finally:
        for name in datasets:
            del ADAPTERS[name]


@contextlib.contextmanager
def fake_qwen(made):
    """The real client and a real child process; only the model behind them is missing."""
    file = made.home / "model.gguf"
    file.write_bytes(b"not a model")

    @contextlib.contextmanager
    def generator(log):
        with swapped(G, NEED_FREE_MIB=0):
            server = G.QwenServer(file, file, file, log, identity={"model": "fake"})
        server.command = [sys.executable, str(Path(__file__).with_name("fake_llama_server.py")),
                          str(server.port)]
        with server:
            yield server
    made.generator, made.generator_paths = generator, dict
    yield


# ------------------------------------------------------ the main datasets' own files
@needs("numpy", "PIL")
def test_fairvlmed_files_are_read_and_its_validation_split_stays_unused() -> None:
    import csv

    import numpy

    from m1.multidomain.adapters import AdapterError, FairVLMed
    from m1.multidomain.prepare import load_prepared, prepare

    with tempfile.TemporaryDirectory() as folder:
        root, rows = Path(folder) / "FairVLMed", []
        for n in range(40):
            use = "Training" if n < 28 else "Validation" if n < 32 else "Test"
            name = f"data_{n + 1:05d}.npz"
            (root / "extracted" / use).mkdir(parents=True, exist_ok=True)
            numpy.savez(root / "extracted" / use / name, glaucoma=numpy.int64(n % 2),
                        slo_fundus=numpy.asarray(picture("ophthalmology", n).convert("L")))
            rows.append({"filename": name, "use": use.lower(), "glaucoma": ["no", "yes"][n % 2],
                         "note": f"note {n},\nsecond line", "gpt4_summary": f"summary {n}"})
        (root / "annotations").mkdir()
        with open(root / "annotations" / "data_summary.csv", "w", encoding="utf-8",
                  newline="") as handle:
            table = csv.DictWriter(handle, rows[0])
            table.writeheader()
            table.writerows(rows)
        before = sorted(root.rglob("*"))
        out = Path(folder) / "out"
        prepare(FairVLMed(), root, out, limit=100, seed=1, say=lambda _: None)
        records, *_ = load_prepared(out)
        reserved = {r["filename"] for r in rows if r["use"] == "validation"}
        assert len(records) == 36 and not reserved & {r.source_id for r in records}
        assert {r.split for r in records if int(r.source_id[5:10]) > 32} == {"test"}
        assert {r.split for r in records if int(r.source_id[5:10]) <= 28} == {"train", "val"}
        assert {r.text_type for r in records} == {"generated_description"}
        assert {r.patient_id for r in records} == {None}
        assert sorted(root.rglob("*")) == before
        notes = list(FairVLMed("note").rows(root))
        assert len(notes) == 36 and notes[0]["original_text"].startswith("note 0")
        assert notes[0]["text_type"] == "clinical_note"
        table = root / "annotations" / "data_summary.csv"
        table.write_text(table.read_text(encoding="utf-8").replace("gpt4_summary", "x"),
                         encoding="utf-8")
        refuses(AdapterError, lambda: list(FairVLMed().rows(root)), "gpt4_summary")


@needs("numpy", "PIL")
def test_iu_xray_uses_only_the_studies_whose_images_were_matched() -> None:
    from m1.multidomain.adapters import AdapterError, IUXray
    from m1.multidomain.prepare import load_prepared, prepare
    from m1.tests.test_iu_ingest import _fixture
    from tools.iu_ingest import audit, safe_extract

    with tempfile.TemporaryDirectory() as folder:
        base = Path(folder)
        annotations, archive, info = _fixture(base)
        root = base / "IU-Xray"
        safe_extract(archive, root / "extracted")
        write_json(root / "manifest.json",
                   audit(root / "extracted", annotations, root / "images", info))
        rows = list(IUXray(annotations).rows(root))
        assert {r["source_id"] for r in rows} == {"CXR101_IM-1", "CXR201_IM-1"}
        assert {r["split"] for r in rows} == {"train", "val"}          # not the raw field
        prepare(IUXray(annotations), root, base / "out", limit=10, seed=1, say=lambda _: None)
        records, *_ = load_prepared(base / "out")
        assert records and all(r.text_type == "clinical_report" for r in records)
        assert all(r.diagnosis is None for r in records)
        refuses(AdapterError, lambda: list(IUXray().rows(root)), "annotations")


@needs("numpy", "PIL")
def test_ham10000_is_read_from_isic_and_from_the_dataverse_table() -> None:
    from m1.multidomain.adapters import AdapterError, HAM10000
    from m1.multidomain.prepare import load_prepared, prepare

    names = ["Melanoma, NOS", "Nevus"]
    with tempfile.TemporaryDirectory() as folder:
        base = Path(folder)
        site, items = {}, []
        for n in range(30):
            buffer = io.BytesIO()
            picture("dermatology", n).save(buffer, "JPEG")
            site[f"/{n}.jpg"] = buffer.getvalue()
            items.append({"isic_id": f"ISIC_{n:07d}", "copyright_license": "CC-BY-NC",
                          "files": {"full": {"url": f"URL/{n}.jpg", "size": len(site[f"/{n}.jpg"])}},
                          "metadata": {"clinical": {
                              "diagnosis_3": names[n % 2], "lesion_id": f"IL_{n // 2}_{n % 2}",
                              "diagnosis_confirm_type": "histopathology"}}})
        with web(site) as (url, _), swapped(
                Q, need_space=lambda *_: None, _json=lambda _: {
                    "results": json.loads(json.dumps(items).replace("URL", url)),
                    "count": 30, "next": None}):
            got = Q.fetch_isic(base / "isic", 20, 1, lambda _: None)
        assert got["images"] == 20
        prepare(HAM10000(), base / "isic", base / "out", limit=100, seed=1, say=lambda _: None)
        records, *_ = load_prepared(base / "out")
        assert {r.diagnosis for r in records} == {"melanoma, nos", "nevus"}
        assert {r.text_type for r in records} == {"diagnostic_label"}
        assert {r.patient_id for r in records} == {None}

        (base / "isic" / "HAM10000_metadata.csv").write_text(
            "lesion_id,image_id,dx,dx_type\n" + "".join(
                f"HAM_{p.stem},{p.stem},mel,histo\n"
                for p in (base / "isic" / "images").glob("*.jpg")), encoding="utf-8")
        assert {r["diagnosis"] for r in HAM10000().rows(base / "isic")} == {"melanoma"}
        table = base / "isic" / "HAM10000_metadata.csv"
        table.write_text(table.read_text().replace(",mel,", ",xyz,"))
        refuses(AdapterError, lambda: list(HAM10000().rows(base / "isic")), "unknown class")


# ----------------------------------------------------------- embeddings and indexes
@needs("numpy", "PIL", "faiss")
def test_embedding_continues_after_a_stop_and_gives_the_same_vectors() -> None:
    import numpy

    from m1.multidomain.embed import embed
    from m1.multidomain.prepare import load_prepared

    with project(build=False) as made:
        name = made.datasets()[0]
        records, manifest, report = load_prepared(made.prepared_dir(name))

        class Stops(ColourEncoder):
            calls = 0

            def encode_images(self, images):
                Stops.calls += 1
                if Stops.calls == 3:
                    raise KeyboardInterrupt
                return super().encode_images(images)

        said = []
        run = functools.partial(
            embed, records, made.root(name), records_sha256=report["records_sha256"],
            split_manifest_sha256=manifest["sha256"], batch_size=5, say=said.append)
        try:
            run(Stops(), made.home / "a")
        except KeyboardInterrupt:
            pass
        run(ColourEncoder(), made.home / "a")
        run(ColourEncoder(), made.home / "b")
        assert any("continue images at 10" in s for s in said)
        for side in ("images", "texts"):
            assert numpy.array_equal(numpy.load(made.home / "a" / f"{side}.npy"),
                                     numpy.load(made.home / "b" / f"{side}.npy"))
        # A changed picture must not be embedded under the old record.
        picture("radiology", 99).save(made.root(name) / "3.png")
        refuses(MultiDomainError, lambda: run(ColourEncoder(), made.home / "c"), "changed")


def test_a_batch_is_halved_when_the_gpu_is_full() -> None:
    if not importlib.util.find_spec("numpy"):
        return
    import numpy

    from m1.multidomain.embed import _batch

    def encode(items):
        if len(items) > 2:
            raise RuntimeError("CUDA out of memory")
        return numpy.array(items)

    assert _batch(encode, [1, 2, 3, 4, 5, 6, 7]).tolist() == [1, 2, 3, 4, 5, 6, 7]


@needs("numpy", "PIL", "faiss")
def test_index_holds_training_records_only_and_refuses_what_does_not_fit() -> None:
    from m1.multidomain.encoders import EncoderMismatch
    from m1.multidomain.index import DomainIndex, IndexProblem, build

    with project() as made:
        index = made.domain_index("all")
        assert {r["split"] for r in index.rows} == {"train"}
        for key in ("encoder_checkpoint_sha256", "preprocessing", "dim", "count", "created",
                    "sources", "files", "schema"):
            assert index.meta[key], key
        assert set(index.meta["domains"]) == set(DOMAINS)

        part = made.part("colours-radiology")
        other = {**part.embeddings, "encoder": {**part.embeddings["encoder"],
                                                "fingerprint": "f" * 64}}
        refuses(EncoderMismatch, lambda: build(
            "x", [part, dataclasses.replace(part, embeddings=other)], made.home / "x"))
        leaky = [dataclasses.replace(r, split="train") for r in part.records]
        refuses(S.LeakageError, lambda: build(
            "x", [dataclasses.replace(part, records=leaky)], made.home / "x"))

        made.encoder_name = "colour"                      # another encoder, the same index
        with ColourEncoder("other") as encoder:
            refuses(EncoderMismatch, lambda: made.find(
                encoder, image=picture("radiology", 1), domain="radiology"), "mean nothing")
        refuses(IndexProblem, lambda: index.search([1, 2, 3], "texts", 1), "3 values")

        path = made.index_dir("radiology") / "rows.jsonl"
        path.write_text(path.read_text() + "\n")
        refuses(IndexProblem, lambda: DomainIndex(made.index_dir("radiology")), "changed")


@needs("numpy", "PIL", "faiss")
def test_domains_are_told_apart_and_a_stranger_is_refused() -> None:
    from PIL import Image

    with project() as made, ColourEncoder() as encoder:
        for domain in DOMAINS:
            found = made.find(encoder, image=picture(domain, 77))
            assert found["domain"] == domain, found["domain_choice"]
            assert {c["domain"] for c in found["retrieval"]["candidates"]} == {domain}
        stranger = made.find(encoder, image=Image.new("RGB", (50, 50), (0, 220, 255)))
        assert stranger["domain"] is None and stranger["retrieval"] is None
        manual = made.find(encoder, image=picture("radiology", 77), domain="dermatology")
        assert manual["domain"] == "dermatology"
        refuses(MultiDomainError, lambda: made.find(encoder, text="x"), "needs an image")


@needs("numpy", "PIL", "faiss")
def test_all_four_directions_search_the_side_they_name() -> None:
    with project() as made, ColourEncoder() as encoder:
        for direction in R.DIRECTIONS:
            found = made.find(encoder, image=picture("radiology", 5), text="radiology report 5",
                              domain="all", direction=direction)["retrieval"]
            assert found["direction"] == direction
            assert found["candidates"][0]["domain"] == "radiology"
        # Bare labels: comparing texts would return one class for every image.
        default = made.find(encoder, image=picture("pathology", 5), domain="pathology")
        assert default["retrieval"]["direction"] == "image_to_image"
        default = made.find(encoder, image=picture("radiology", 5), domain="radiology")
        assert default["retrieval"]["direction"] == "image_to_text"


@needs("numpy", "PIL", "faiss")
def test_a_query_never_finds_itself_its_patient_or_its_own_words() -> None:
    with project() as made, ColourEncoder() as encoder:
        part = made.part("colours-radiology")
        own = next(r for r in part.records if r.split == "train")
        twin = next(r for r in part.records if r.split == "train" and r is not own)
        for query in (R.QueryIdentity(record_id=own.record_id),
                      R.QueryIdentity(image_checksum=own.image_checksum),
                      R.QueryIdentity(written_text=own.original_text.upper()),
                      R.QueryIdentity(group=made.domain_index("radiology").rows[
                          [r["record_id"] for r in made.domain_index("radiology").rows]
                          .index(own.record_id)]["group"])):
            found = made.find(encoder, image=picture("radiology", int(own.source_id)),
                              domain="radiology", query=query)["retrieval"]
            names = {c["record_id"] for c in found["candidates"]}
            assert own.record_id not in names
            assert own.record_id in {x["record_id"] for x in found["left_out"]}
        assert twin.record_id != own.record_id


# ------------------------------------------------------------- context and evidence
def candidate(n, diagnosis=None, kept=True, text="a", text_type="clinical_report", label="R1"):
    return {"kept": kept, "diagnosis": diagnosis, "group": f"g{n}", "text_type": text_type,
            "generated_text": text_type == "generated_description", "record_id": f"d/{n}",
            "text": text, "shown_as": label if kept else None}


def test_evidence_is_called_missing_thin_conflicting_or_consistent() -> None:
    cases = {
        "insufficient": [candidate(1, "a", kept=False)],
        "thin": [candidate(1, "a"), candidate(1, "a")],
        "conflicting": [candidate(1, "a"), candidate(2, "b")],
        "consistent": [candidate(1, "a"), candidate(2, "a"), candidate(3, "b")],
        "agreement_not_checked": [candidate(1), candidate(2)]}
    for status, rows in cases.items():
        assert R.judge(rows)["status"] == status
    assert "GPT-4" in " ".join(R.judge([
        candidate(1, text_type="generated_description"), candidate(2)])["warnings"])


class Rows:
    """An index with given scores, without FAISS."""

    def __init__(self, scores):
        self.scores = scores
        self.rows = [{**record(i).to_dict(), "group": str(i)} for i in range(len(scores))]
        self.meta = {"name": "t", "files": {}, "count": len(scores), "substitute_data": False}

    def search(self, vector, side, k, *, leave_out=()):
        return [(i, s) for i, s in enumerate(self.scores) if i not in leave_out][:k]


def test_context_is_cut_at_a_drop_and_at_the_lowest_useful_score() -> None:
    index = Rows([0.50, 0.499, 0.40, 0.399])
    found = R.search(index, None, 100.0, R.RetrieverSettings())
    assert found["kept"] == 2 and "drops from 0.499 to 0.400" in found["selection"]["explanation"]
    found = R.search(index, None, 1.0, R.RetrieverSettings(min_score={"image_to_text": 0.45}))
    assert found["kept"] == 2 and "below" in found["candidates"][2]["reason"]
    found = R.search(index, None, 1.0, R.RetrieverSettings(min_score={"image_to_text": 0.9}))
    assert found["kept"] == 0 and found["evidence"]["status"] == "insufficient"
    refuses(MultiDomainError, lambda: R.RetrieverSettings(direction="sideways"))


# ----------------------------------------------------------------- prompts, parsing
def test_both_conditions_differ_only_in_the_records() -> None:
    records = [{"label": "R1", "text": "SECRET", "text_type": "generated_description",
                "record_ids": ["d/1", "d/2"]}]
    without = G.build_prompt("Is it red?", "pathology", [])
    with_them = G.build_prompt("Is it red?", "pathology", records)
    assert "GPT-4 summary" in with_them and "retrieved 2 times" in with_them
    assert "SECRET" not in without
    rest = with_them.replace(G.CITE, G.NOTHING_TO_CITE)
    start, end = rest.index("\nThese 1"), rest.index("SECRET") + len("SECRET\n")
    assert rest[:start] + rest[end:] == without


def test_no_usable_record_means_exactly_the_prompt_without_retrieval() -> None:
    nothing = {"candidates": [candidate(1, kept=False)]}
    assert G.shown_records(nothing) == []


def test_replies_are_parsed_and_invented_citations_reported() -> None:
    text = "**Answer:** Yes\n**Image:** a red area.\nIt is large.\nEvidence: [R1] agrees, R7 too"
    parsed = G.parse(text, [{"label": "R1"}])
    assert parsed["answer"] == "Yes" and parsed["image"].endswith("large.")
    assert (parsed["cited"], parsed["invented_citations"]) == (["R1"], ["R7"])
    assert parsed["followed_form"] and not G.parse("It is red.", [])["followed_form"]


def test_long_records_are_shortened_to_fit_and_marked() -> None:
    shown = G.shown_records({"candidates": [
        candidate(i, text="x" * 5000, label=f"R{i}") for i in range(1, 4)]})
    assert sum(len(r["text"]) for r in shown) <= G.MAX_EVIDENCE_CHARS
    assert all(r["cut"] for r in shown)


# -------------------------------------------------------------------------- scoring
def test_questions_follow_what_a_record_can_support() -> None:
    label = record(text_type="diagnostic_label", labels=("exudates marked",),
                   diagnosis="exudates marked")
    task = E.question_for(label, ["exudates marked", "no exudates marked"])
    assert (task["kind"], task["reference"]) == ("yes_no", "yes")
    assert E.question_for(dataclasses.replace(label, diagnosis="b"), ["a", "b", "c"]
                          )["kind"] == "choice"
    assert E.question_for(record(diagnosis="a"), ["a", "b"])["kind"] == "description"
    generated = E.question_for(record(text_type="generated_description", diagnosis="a"), ["a"])
    assert generated["kind"] == "no_reference" and generated["reference"] is None


def test_an_answer_that_names_several_options_is_not_correct() -> None:
    task = {"kind": "choice", "reference": "melanoma", "options": ["melanoma", "nevus"]}
    assert E.is_correct("Melanoma.", task) is True
    assert E.is_correct("melanoma or nevus", task) is False
    assert E.is_correct("unclear", task) is False
    task = {"kind": "yes_no", "reference": "no"}
    assert E.is_correct("No, none.", task) and not E.is_correct("Cannot be determined", task)
    assert E.is_correct("anything", {"kind": "description"}) is None
    assert E.chosen_option("basal cell carcinoma", ["carcinoma", "basal cell carcinoma"]) \
        == "basal cell carcinoma"


def test_reports_get_word_overlap_and_never_an_accuracy() -> None:
    task = {"kind": "description", "reference": "No effusion. Cardiomegaly is present."}
    result = {"answer": "There is cardiomegaly and pneumonia, but no effusion.", "image": None,
              "records": [], "invented_citations": []}
    score = E.score_answer(result, task)
    assert score["correct"] is None and 0 < score["rouge_l"] < 1
    assert score["unsupported"] == ["pneumonia"]
    backed = E.score_answer({**result, "records": [{"text": "old pneumonia"}]}, task)
    assert backed["unsupported"] == [] and backed["not_in_reference"] == ["pneumonia"]
    assert E.findings("no edema; nevi seen") == {"nevus"}


def test_summary_pairs_the_conditions_and_counts_failures() -> None:
    def case(without, with_records):
        score = {"kind": "yes_no", "invented_citations": 0}
        return {"scores": {"no_rag": {**score, "correct": without},
                           "rag": {**score, "correct": with_records}},
                "answers": {"no_rag": {"seconds": 1}, "rag": {"seconds": 3}}}
    out = E.summarise([case(False, True), case(False, True), case(True, False),
                       {"scores": {"no_rag": {}}, "answers": {}}])
    assert out["failed"] == 1 and out["answered_both_ways"] == 3
    assert (out["no_rag"]["accuracy"], out["rag"]["accuracy"]) == (1 / 3, 2 / 3)
    assert out["changed_by_rag"] == {"corrected": 2, "made_wrong": 1, "exact_p": 1.0}


@needs("numpy")
def test_encoders_are_compared_on_the_same_records_and_a_failure_cannot_win() -> None:
    def measured(ranks, digest="x"):
        return {"status": "measured", "split": "val", "records_digest": digest,
                "retrieval": {"radiology": {"image_to_text": {
                    "mrr": sum(ranks) / len(ranks), "reciprocal_ranks": ranks}}}}
    good, bad = measured([1.0] * 40), measured([0.2] * 40)
    failed = {"status": "not measured", "reason": "no memory"}
    out = E.compare_encoders({"a": bad, "b": good, "c": failed})
    assert out["chosen"] == "b" and out["gap_to_second"]["ci95"][0] > 0
    assert out["not_measured"] == {"c": "no memory"}
    assert "chance" in E.compare_encoders({"a": good, "b": good})["reason"]
    assert "nothing was compared" in E.compare_encoders({"a": good})["reason"]
    assert E.compare_encoders({"c": failed})["chosen"] is None
    refuses(ValueError, lambda: E.compare_encoders({"a": good, "b": measured([1.0], "y")}))


@needs("numpy")
def test_own_text_ranks_treat_copies_as_one_and_ties_as_misses() -> None:
    import numpy

    records = [record(1, original_text="x"), record(2, original_text="x"),
               record(3, original_text="y")]
    images = numpy.eye(3, dtype="float32")
    texts = numpy.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], "float32")
    out = E.paired_retrieval(records, images, texts)
    assert out["distinct_texts"] == 2 and out["image_to_text"]["recall@1"] == 1
    flat = E.paired_retrieval(records, numpy.ones((3, 3)), numpy.ones((3, 3)))
    assert flat["image_to_text"]["recall@1"] == 0


# ---------------------------------------------------------------------- preference
def test_preference_pairs_follow_the_papers_three_cases() -> None:
    task = {"kind": "yes_no", "reference": "yes", "question": "q"}

    def kinds(image_rag, image_only, noised_rag, noised_only):
        given = dict(image_rag=image_rag, image_only=image_only, noised_rag=noised_rag,
                     noised_only=noised_only)
        return [p["kind"] for p in P.pairs_from(
            {k: {"answer": v, "raw": v, "prompt": k} for k, v in given.items()}, task)]
    assert kinds("yes", "yes", "yes", "no") == ["cross_modality"]
    assert kinds("yes", "no", "no", "no") == ["overall_uses_evidence"]
    assert kinds("no", "yes", "yes", "no") == ["overall_resists_evidence"]
    assert kinds("yes", "yes", "yes", "yes") == []
    assert P.pairs_from({"image_rag": {"answer": "x"}}, {"kind": "description"}) == []
    refuses(MultiDomainError, lambda: P.collect(
        [{"record_id": "d/1", "split": "test"}], lambda *_: {}), "training records only")


# -------------------------------------------------------------------- the whole way
@needs("numpy", "PIL", "faiss")
def test_answers_evaluation_and_preference_data_run_end_to_end() -> None:
    with project() as made, fake_qwen(made):
        seen = []
        out = made.answer(picture("ophthalmology", 77), "Is there a lesion?",
                          progress=lambda s: seen.append((s, ColourEncoder.opened)))
        assert out["domain"] == "ophthalmology" and set(out["answers"]) == {"rag", "no_rag"}
        assert out["answers"]["no_rag"]["records"] == []
        assert out["answers"]["rag"]["invented_citations"] == ["R99"]
        assert out["answers"]["rag"]["tokens"]["image_tokens"] == 256
        # The encoder is gone before the language model is loaded.
        assert next(n for s, n in seen if "Qwen" in s) == ColourEncoder.opened
        saved = json.loads((Path(out["folder"]) / "answer.json").read_text(encoding="utf-8"))
        assert saved["retrieval"]["candidates"][0]["license"] == "CC0"

        result = made.evaluate_answers(per_domain=2)
        assert result["all"]["answered_both_ways"] == 8 and result["all"]["failed"] == 0
        cases = [json.loads(x) for x in (Path(result["folder"]) / "cases.jsonl").read_text(
            encoding="utf-8").splitlines()]
        train = {r["record_id"] for r in made.domain_index("all").rows}
        for case in cases:
            assert case["record_id"] not in train
            used = {i for r in case["answers"]["rag"]["records"] for i in r["record_ids"]}
            assert used <= train
        assert result["domains"]["radiology"]["rag"]["accuracy"] is None     # reports
        assert result["domains"]["dermatology"]["rag"]["checkable_answers"] == 2

        report = made.preference_data(per_domain=2)
        assert report["counts"]["cases"] == 4                                # labels only
        assert "not run" in report["training"]


@needs("numpy", "PIL", "faiss")
def test_a_failed_answer_is_recorded_and_the_rest_goes_on() -> None:
    from m1.inference.medgemma import GenerationError

    class Broken:
        identity = {"model": "stub"}
        calls = 0

        def answer(self, image_png, prompt):
            Broken.calls += 1
            if Broken.calls == 2:
                raise GenerationError("out of memory")
            return {"text": "Answer: Yes"}

    with project() as made:
        result = made.evaluate_answers(per_domain=1, backend=Broken())
        assert result["all"]["failed"] == 1 and result["all"]["answered_both_ways"] == 3
        refuses(MultiDomainError, lambda: made.answer(picture("radiology", 1), "x"),
                "not configured")
        run = sorted((made.home / "runs").glob("*answer"))[-1]
        assert "not configured" in json.loads((run / "answer.json").read_text())["error"]


@needs("numpy", "PIL", "faiss")
def test_retrieval_evaluation_and_benchmark_measure_held_out_records() -> None:
    with project() as made:
        out = made.evaluate_retrieval("test")
        for entry in out["datasets"].values():
            assert entry["unified_index_same_domain"]["image_to_image"]["precision@5"] == 1
        labels = out["datasets"]["colours-pathology"]["domain_index"]
        assert "answer itself" in labels["text_to_text"]["not_measured"]
        made.benchmark(batch_size=4)
        assert made.compare()["chosen"] == "colour"
        made.benchmark_failed("later failure")            # must not replace the measurement
        assert made.status()["benchmarks"] == {"colour": "measured"}


def test_the_generator_is_started_with_options_its_version_has() -> None:
    with tempfile.TemporaryDirectory() as folder, swapped(G, NEED_FREE_MIB=0):
        file = Path(folder) / "x"
        file.write_bytes(b"")
        command = G.QwenServer(file, file, file, file, identity={}, gpu_layers=20).command
        assert command[command.index("-ngl") + 1] == "20" and "--lazy-mode" not in command
        refuses(G.GenerationError, lambda: G.QwenServer(
            file, Path("nowhere.gguf"), file, file, identity={}), "not found")
    with swapped(G, ram_mib=lambda: {"available": 900}), tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "x"
        file.write_bytes(b"")
        refuses(G.GenerationError, lambda: G.QwenServer(
            file, file, file, file, identity={}), "900 MB")


# ----------------------------------------------------------------- configuration
def test_configuration_mistakes_are_named() -> None:
    if not importlib.util.find_spec("numpy"):
        return
    from m1.multidomain.project import ConfigProblem, load_config

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "mmed.toml"
        refuses(ConfigProblem, lambda: load_config(path), "copy configs")
        for text, word in {
            'home = "D:\\data"': "single quotes", "home = 'x'": "required",
            "home = 'x'\nencoder = 'y'\ncolour = 1": "colour",
            "home = 'x'\nencoder = 'y'\n[datasets.nope]\nroot = 'z'": "nope",
            "home = 'x'\nencoder = 'y'\n[datasets.ham10000]": "root",
            "home = 'x'\nencoder = 'y'\n[generator]\nmodle = 'z'": "generator.modle",
        }.items():
            path.write_text(text, encoding="utf-8")
            refuses(ConfigProblem, lambda: load_config(path), word)
        example = load_config(Path(__file__).resolve().parents[2] / "configs/mmed.windows.toml")
        assert set(example.domains) == set(DOMAINS)


# ---------------------------------------------------------------------- downloads
@contextlib.contextmanager
def web(files, *, drop_after=None):
    """A server with byte ranges. ``drop_after`` cuts the first reply short."""
    state = {"drops": 1 if drop_after else 0, "ranges": [], "auth": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            data, part = files.get(self.path), self.headers.get("Range")
            state["auth"].append(self.headers.get("Authorization"))
            if data is None:
                return self.send_error(404)
            start, end = 0, len(data)
            if part:
                state["ranges"].append(part)
                first, last = part.removeprefix("bytes=").split("-")
                start, end = int(first), min(len(data), int(last) + 1 if last else len(data))
                if start >= len(data):
                    return self.send_error(416)
            self.send_response(206 if part else 200)
            self.send_header("Content-Length", str(end - start))
            self.end_headers()
            body = data[start:end]
            if state["drops"]:
                state["drops"] = 0
                body = body[:drop_after]
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        server.server_close()


def test_a_broken_download_continues_and_is_checked() -> None:
    data = bytes(range(256)) * 4000
    good = Q.RemoteFile("f", "", len(data), hashlib.sha256(data).hexdigest(),
                        hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest())
    with web({"/f": data}, drop_after=300_000) as (url, state), \
            tempfile.TemporaryDirectory() as folder:
        path = Q.download(f"{url}/f", Path(folder) / "f", wait_s=0)
        assert path.read_bytes() == data and state["ranges"] == ["bytes=300000-"]
        assert Q.check_file(path, good) == good.sha256
        for wrong in ({"size": 5}, {"sha256": "0" * 64}, {"git_sha1": "0" * 40}):
            refuses(Q.AcquireError, lambda: Q.check_file(path, dataclasses.replace(good, **wrong)))
        refuses(Q.AcquireError, lambda: Q.download(f"{url}/gone", Path(folder) / "g"),
                "not found")
        source = dataclasses.replace(Q.SOURCES["biomedclip"], files=(
            dataclasses.replace(good, url=f"{url}/f", sha256="0" * 64),))
        with swapped(Q, need_space=lambda *_: None):
            refuses(Q.AcquireError, lambda: Q.fetch_files(source, Path(folder), lambda _: None))
        assert not (Path(folder) / "f").exists(), "a damaged file must not stay in place"


def test_single_images_are_read_out_of_a_remote_zip() -> None:
    images = {f"PMC{n}_F1_1.jpg": bytes([n]) * (900 + n) for n in range(1, 60)}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for n, (name, data) in enumerate(images.items()):
            archive.writestr(f"folder/{name}", data,
                             zipfile.ZIP_DEFLATED if n % 2 else zipfile.ZIP_STORED)
    blob = buffer.getvalue()
    captions = "\n".join(json.dumps({"image": n, "caption":
                                     "Hematoxylin and eosin stained section of the liver, ×200."})
                         for n in images).encode()
    with web({"/z": blob, "/c": captions}) as (url, _), \
            tempfile.TemporaryDirectory() as folder, \
            swapped(Q, need_space=lambda *_: None, article_licenses=lambda a: {
                x: "CC BY" for x in a if x != "PMC3"}):
        source = dataclasses.replace(Q.SOURCES["pmc-oa-pathology"], files=(
            Q.RemoteFile("c.jsonl", f"{url}/c", len(captions)),
            Q.RemoteFile("z.zip", f"{url}/z", len(blob))))
        out = Q.fetch_pmc_oa(source, Path(folder), 20, 1, lambda _: None)
        assert out["images"] == 20 and out["absent_in_archive"] == []
        for path in (Path(folder) / "images").iterdir():
            assert path.read_bytes() == images[path.name]
        assert not (Path(folder) / "images" / "PMC3_F1_1.jpg").exists()
        rows = list(ADAPTERS["pmc-oa-pathology"]().rows(Path(folder)))
        assert len(rows) == 20 and {r["license"] for r in rows} == {"CC BY"}
        assert all(r["source_id"].startswith(r["article_id"] + "_") for r in rows)
        assert {r["text_type"] for r in rows} == {"image_caption"}


def test_manifest_covers_all_domains_and_pins_every_model_file() -> None:
    listed = json.loads(json.dumps(Q.manifest()))
    main = {s.domain for s in Q.SOURCES.values() if s.role == "dataset" and not s.substitute}
    assert main == set(DOMAINS)
    for source in Q.SOURCES.values():
        assert source.license and source.license_url
        if source.role != "dataset":
            assert all(f.size and (f.sha256 or f.git_sha1) for f in source.files), source.id
    saved = Path(__file__).resolve().parents[2] / "docs/acquisition_manifest.json"
    assert json.loads(saved.read_text(encoding="utf-8")) == listed, \
        "run: python tools/mmed.py manifest --out docs/acquisition_manifest.json"
    refuses(Q.AcquireError, lambda: Q.acquire("fairvlmed", Path("x")), "not downloaded")


def test_histology_captions_are_told_from_other_figures() -> None:
    assert Q.is_histology("Hematoxylin and eosin staining of a skin biopsy showing atypia")
    for caption in ("CT scan of the chest with contrast, arrow at the mass",
                    "H&E", "Kaplan-Meier plot of survival after H&E grading of tumours"):
        assert not Q.is_histology(caption)


# ----------------------------------------------------------------------------- app
@needs("numpy", "PIL", "faiss")
def test_workbench_runs_one_job_at_a_time_and_reports_failures() -> None:
    from app.workbench import BadRequest, Busy, Workbench

    with project() as made, fake_qwen(made):
        bench = Workbench(lambda: made)
        buffer = io.BytesIO()
        picture("dermatology", 77).save(buffer, "PNG")
        image = base64.b64encode(buffer.getvalue()).decode()
        for wrong in ({}, {"image": image}, {"image": "??", "question": "q"},
                      {"image": base64.b64encode(b"x").decode(), "question": "q"},
                      {"image": image, "question": "q", "mode": "x"},
                      {"image": image, "question": "q", "direction": "x"},
                      {"image": image, "question": "q", "domain": "nope"},
                      {"image": image, "question": "q" * 1001}):
            refuses(BadRequest, lambda: bench.start(wrong))

        def finish(job_id):
            for _ in range(600):
                if (job := bench.job(job_id))["state"] != "running":
                    return job
                time.sleep(0.05)
            raise AssertionError("the job did not end")

        started = bench.start({"image": image, "question": "What is it?"})["id"]
        refuses(Busy, lambda: bench.start({"image": image, "question": "q"}))
        job = finish(started)
        assert job["state"] == "done" and job["result"]["domain"] == "dermatology"
        assert set(job["result"]["answers"]) == {"rag", "no_rag"}
        assert json.loads(json.dumps(job)) == job
        assert bench.evidence_image(started, 1)[:4] == b"\x89PNG"
        refuses(KeyError, lambda: bench.evidence_image(started, 99))
        refuses(KeyError, lambda: bench.job("other"))

        del made.generator, made.generator_paths      # the real ones, not configured here
        job = finish(bench.start({"image": image, "question": "q"})["id"])
        assert job["state"] == "failed" and "not configured" in job["error"]
        assert bench.status()["ready"]

    class Missing:
        def __call__(self):
            raise MultiDomainError("no configuration")
    assert Workbench(Missing()).status() == {"ready": False, "problem": "no configuration"}


def test_command_line_reports_errors_without_a_traceback() -> None:
    if not importlib.util.find_spec("numpy"):
        return
    from tools import mmed

    err = io.StringIO()
    with contextlib.redirect_stderr(err), tempfile.TemporaryDirectory() as folder:
        assert mmed.main(["--config", str(Path(folder) / "none.toml"), "status"]) == 2
        write_json(Path(folder) / "x.json", {})
        assert mmed.main(["check-model", "biomedclip", folder]) == 2
    assert "copy configs" in err.getvalue()
