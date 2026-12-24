"""The whole pipeline over one folder: what the command line and the app both call.

    <home>/raw/<source>              downloads, untouched after they are checked
    <home>/models/<encoder>          encoder weights
    <home>/prepared/<dataset>        records, split manifest, report
    <home>/fingerprints              image fingerprints of all datasets, only to save time
    <home>/duplicates                pictures that occur in more than one dataset
    <home>/embeddings/<encoder>/<dataset>
    <home>/indexes/<encoder>/<domain or all>
    <home>/retrievers/<encoder>      domain head, lowest useful scores
    <home>/benchmark/<encoder>.json
    <home>/runs/<time>-<what>        every evaluation and answer
"""

from __future__ import annotations

import contextlib
import hashlib
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

try:
    import tomllib
except ModuleNotFoundError:                  # Python 3.10
    import tomli as tomllib

from m1.data.schema import M1Error
from m1.inference.telemetry import gpu, process_peak_mib, ram_mib
from m1.multidomain import evaluate, identify, preference, retrieve
from m1.multidomain.acquire import SOURCES, in_turn
from m1.multidomain.adapters import ADAPTERS, build as build_adapter
from m1.multidomain.duplicate_report import write_report
from m1.multidomain.duplicates import METHOD, FingerprintStore, across_datasets, compare_methods
from m1.multidomain.embed import embed, load_embeddings
from m1.multidomain.encoders import (
    LOADERS, SharedEncoder, load_encoder, require_same_encoder, sha256_cached,
)
from m1.multidomain.generate import NO_RAG, RAG, Backend, QwenServer, generate, shown_records
from m1.multidomain.images import SAME_PICTURE, diffusion_noise, load_image
from m1.multidomain.index import META as INDEX_META
from m1.multidomain.index import UNIFIED, DomainIndex, Part, build as build_index
from m1.multidomain.prepare import DEFAULT_SEED, load_prepared, prepare, select_rows, utc_now
from m1.multidomain.schema import (
    DOMAINS, MultiDomainError, UnifiedRecord, embedding_text, read_json, write_json, write_jsonl,
)

CONFIG_NAME = "mmed.toml"
AUTO = "auto"
_TOP = {"home", "encoder", "datasets", "encoders", "generator", "retrieval"}
_GENERATOR = {"server", "model", "projector", "gpu_layers", "cpu_only", "allow_other_model"}
COMPARISON = "comparison.json"


class ConfigProblem(MultiDomainError):
    """The configuration file is missing or wrong."""


@dataclass(frozen=True)
class Config:
    home: Path
    encoder: str
    #: domain -> its datasets, in order.
    domains: Mapping[str, tuple[str, ...]]
    #: dataset -> {"root": ..., further options of its adapter}
    datasets: Mapping[str, Mapping[str, Any]]
    encoders: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    generator: Mapping[str, Any] = field(default_factory=dict)
    retrieval: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


def load_config(path: Path) -> Config:
    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except OSError:
        raise ConfigProblem(f"no configuration at {path}; copy configs/mmed.windows.toml "
                            f"to {CONFIG_NAME} and set the folders") from None
    except tomllib.TOMLDecodeError as exc:
        raise ConfigProblem(f"{path}: {exc}. Write Windows paths in 'single quotes'.") from None
    unknown = [*sorted(set(raw) - _TOP),
               *(f"generator.{k}" for k in sorted(set(raw.get("generator", {})) - _GENERATOR)),
               *(f"retrieval.{k}" for k in sorted(set(raw.get("retrieval", {}))
                                                  - {*DOMAINS, UNIFIED}))]
    if unknown:
        raise ConfigProblem(f"{path}: unknown setting(s): {', '.join(unknown)}")
    if not raw.get("home") or not raw.get("encoder"):
        raise ConfigProblem(f"{path}: home and encoder are required")
    datasets, domains = dict(raw.get("datasets", {})), {}
    for name, options in datasets.items():
        if name not in ADAPTERS:
            raise ConfigProblem(f"{path}: unknown dataset {name!r}; known: {sorted(ADAPTERS)}")
        if not options.get("root"):
            raise ConfigProblem(f"{path}: datasets.{name} needs a root")
        domains.setdefault(ADAPTERS[name].domain, []).append(name)
    return Config(Path(raw["home"]), raw["encoder"],
                  {d: tuple(domains[d]) for d in DOMAINS if d in domains}, datasets,
                  raw.get("encoders", {}), raw.get("generator", {}), raw.get("retrieval", {}))


class Project:
    """All stages. Models are loaded one at a time and dropped when a stage ends."""

    def __init__(self, config: Config, *, encoder: str | None = None,
                 say: Callable[[str], None] = print) -> None:
        self.config, self.say = config, say
        self.encoder_name = encoder or config.encoder
        self.home = config.home
        self._indexes: dict[str, DomainIndex] = {}

    # ------------------------------------------------------------------ places
    def prepared_dir(self, dataset: str) -> Path:
        return self.home / "prepared" / dataset

    def embeddings_dir(self, dataset: str) -> Path:
        return self.home / "embeddings" / self.encoder_name / dataset

    def index_dir(self, name: str) -> Path:
        return self.home / "indexes" / self.encoder_name / name

    def retriever_dir(self) -> Path:
        return self.home / "retrievers" / self.encoder_name

    def root(self, dataset: str) -> Path:
        return Path(self.config.datasets[dataset]["root"])

    def datasets(self) -> list[str]:
        return [name for names in self.config.domains.values() for name in names]

    def run_dir(self, what: str) -> Path:
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        for n in range(1000):
            folder = self.home / "runs" / (f"{stamp}-{what}" + (f"-{n}" if n else ""))
            with contextlib.suppress(FileExistsError):
                folder.mkdir(parents=True)
                return folder
        raise MultiDomainError("no free run folder")

    # ------------------------------------------------------------------ stages
    def fingerprints(self, *, read_only: bool = False) -> FingerprintStore:
        return FingerprintStore(self.home / "fingerprints" / "outlines.sqlite",
                                read_only=read_only)

    def _adapter(self, dataset: str) -> Any:
        if dataset not in self.config.datasets:
            raise ConfigProblem(f"{dataset!r} is not in the configuration")
        options = {k: v for k, v in self.config.datasets[dataset].items() if k != "root"}
        return build_adapter(dataset, options)

    def prepare(self, dataset: str, *, limit: int, seed: int,
                exhaustive: bool = False) -> dict[str, Any]:
        adapter = self._adapter(dataset)
        with self.fingerprints() as store:
            return prepare(adapter, self.root(dataset), self.prepared_dir(dataset), limit=limit,
                           seed=seed, say=self.say, store=store, exhaustive=exhaustive)

    def duplicates(self) -> dict[str, Any]:
        """The same picture in two prepared datasets. Reads them and changes none of them.

        A report about exactly these records is used again.
        """
        path = self.home / "duplicates" / "across_datasets.json"
        parts, sources = {}, {}
        for name in self.datasets():
            if (self.prepared_dir(name) / "prepare_report.json").is_file():
                records, manifest, report = load_prepared(self.prepared_dir(name))
                parts[name] = (self.root(name), records, manifest)
                sources[name] = {"records_sha256": report["records_sha256"],
                                 "split_manifest_sha256": manifest["sha256"]}
        if len(parts) < 2:
            raise MultiDomainError("fewer than two datasets are prepared; there is nothing to "
                                   "compare between datasets")
        same = {"schema": "mmed.duplicates/1", "sources": sources, "method": METHOD,
                "same_from": SAME_PICTURE}
        if path.is_file():
            old = read_json(path)
            if all(old.get(k) == v for k, v in same.items()):
                return old
        self.say("looking for the same picture in different datasets")
        with self.fingerprints() as store:
            found = across_datasets(parts, store, say=self.say)
        report = {**same, **found, "created": utc_now()}
        write_json(path, report)
        return report

    def benchmark_duplicates(self, dataset: str, sizes: Sequence[int], *, seed: int,
                             reference_up_to: int, diagnostics: bool = False,
                             largest: int = 10) -> dict[str, Any]:
        """Fast search against the reference on a dataset's own images; prepares nothing.

        ``diagnostics`` also saves every pair and group, and only reads the fingerprint store.
        """
        if largest < 0:
            raise ValueError("largest must not be negative")
        adapter, root = self._adapter(dataset), self.root(dataset)
        rows = select_rows(list(adapter.rows(root)), max(sizes), seed, None)
        folder = self.run_dir("duplicates") if diagnostics else None
        row_of = {row["source_id"]: row for row in rows}

        def save(checksums: Mapping[str, str], pairs: Sequence[Any]) -> dict[str, Any]:
            place = f"components-{len(checksums)}"
            report = write_report(folder / place, dataset, {
                n: {"image_path": row_of[n]["image_path"], "split": row_of[n].get("split"),
                    "image_checksum": c} for n, c in checksums.items()}, pairs, largest=largest)
            for c in report["largest_components"]:
                self.say(f"  {c['component_id']}: {c['size']:,} images {c['splits']}, "
                         f"{c['pairs']:,} pairs, likeness {c['likeness']['min']:.4f} to "
                         f"{c['likeness']['max']:.4f}, median {c['likeness']['median']:.4f}")
            return {"folder": place, **{k: report[k] for k in (
                "pairs", "components", "components_of_two_or_more", "isolated_images", "files")}}

        with self.fingerprints(read_only=diagnostics) as store:
            result = compare_methods(rows, root, store, sizes, reference_up_to=reference_up_to,
                                     say=self.say, keep=save if diagnostics else None)
        folder = folder or self.run_dir("duplicates")
        result = {"schema": "mmed.duplicate_benchmark/1", "dataset": dataset, "seed": seed,
                  "same_from": SAME_PICTURE, **result, "environment": self.environment(),
                  "created": utc_now()}
        write_json(folder / "summary.json", result)
        return {**result, "folder": str(folder)}

    def load_encoder(self, **options: Any) -> SharedEncoder:
        setup = dict(self.config.encoders.get(self.encoder_name, {}))
        kind = setup.pop("kind", self.encoder_name)
        if kind not in LOADERS:
            raise ConfigProblem(f"unknown encoder {kind!r}; known: {', '.join(LOADERS)}")
        folder = Path(setup.pop("path", self.home / "models" / self.encoder_name))
        return load_encoder(kind, folder, **{**setup, **options})

    def embed(self, datasets: Sequence[str] | None = None, *, batch_size: int = 16,
              **options: Any) -> dict[str, Any]:
        out = {}
        with self.load_encoder(**options) as encoder:
            for name in datasets or self.datasets():
                records, manifest, report = load_prepared(self.prepared_dir(name))
                out[name] = embed(
                    records, self.root(name), encoder, self.embeddings_dir(name),
                    records_sha256=report["records_sha256"],
                    split_manifest_sha256=manifest["sha256"], batch_size=batch_size, say=self.say)
        return out

    def part(self, dataset: str) -> Part:
        records, manifest, report = load_prepared(self.prepared_dir(dataset))
        images, texts, meta = load_embeddings(self.embeddings_dir(dataset),
                                              report["records_sha256"])
        return Part(records, images, texts, meta, manifest, report["records_sha256"],
                    report["substitute"], str(self.root(dataset)))

    def index(self, *, unified: bool = True) -> dict[str, Any]:
        """Build the indexes, the lowest useful scores and the domain head."""
        import numpy

        if not self.config.domains:
            raise ConfigProblem("no dataset is configured")
        self._indexes.clear()
        parts = {d: [self.part(n) for n in names] for d, names in self.config.domains.items()}
        across = self.duplicates() if len(self.datasets()) > 1 else None
        tied = across["set_aside"] if across else {}
        if tied:
            self.say(f"{len(tied)} record(s) share a picture with a held-out record of another "
                     "dataset; an index over several datasets leaves them out")
        made = {d: build_index(d, p, self.index_dir(d), across=across) for d, p in parts.items()}
        if unified:
            made[UNIFIED] = build_index(UNIFIED, [x for p in parts.values() for x in p],
                                        self.index_dir(UNIFIED), across=across)
        result: dict[str, Any] = {"indexes": made}
        if len(parts) < 2:
            self.say("only one domain is configured, so there is nothing to tell apart")
            return result

        def rows(split: str, domain: str, side: str) -> Any:
            return numpy.concatenate([
                numpy.asarray(getattr(p, side)[[r.split == split and r.record_id not in tied
                                                for r in p.records]])
                for p in parts[domain]])

        def labelled(split: str) -> tuple[Any, list[str]]:
            blocks = {d: rows(split, d, "images") for d in parts}
            return numpy.concatenate(list(blocks.values())), \
                [d for d, block in blocks.items() for _ in block]

        encoder = next(iter(made.values()))["encoder"]
        floors = retrieve.calibrate(
            {d: self.domain_index(d) for d in parts},
            {d: {"image": rows("val", d, "images"), "text": rows("val", d, "texts")}
             for d in parts})
        write_json(self.retriever_dir() / "min_scores.json", {
            "encoder": encoder, "domains": floors, "created": utc_now(),
            "indexes": {d: m["files"] for d, m in made.items()}})
        head = identify.train(*labelled("train"), encoder)
        identify.save(self.retriever_dir() / "domain_head.json", head)
        scores = {split: identify.evaluate(head, *labelled(split)) for split in ("val", "test")}
        write_json(self.retriever_dir() / "domain_head_scores.json", scores)
        return {**result, "domain_identification": scores, "min_scores": floors}

    # --------------------------------------------------------------- retrieval
    def domain_index(self, name: str) -> DomainIndex:
        if name not in self._indexes:
            self._indexes[name] = DomainIndex(self.index_dir(name))
        return self._indexes[name]

    def settings(self, domain: str, index: DomainIndex) -> retrieve.RetrieverSettings:
        """The domain's own settings; its lowest useful scores only if made for this index."""
        chosen = {"direction": retrieve.default_direction(index),
                  **self.config.retrieval.get(domain, {})}
        path, floors = self.retriever_dir() / "min_scores.json", {}
        if path.is_file():
            stored = read_json(path)
            if stored["indexes"].get(domain) == index.meta["files"]:
                floors = {k: v["min_score"] for k, v in stored["domains"].get(domain, {}).items()}
        floors |= chosen.pop("min_score", {})
        try:
            return retrieve.RetrieverSettings(**chosen, min_score=floors or None)
        except TypeError as exc:
            raise ConfigProblem(f"retrieval.{domain}: {exc}") from None

    def find(self, encoder: SharedEncoder, *, image: Any = None, text: str | None = None,
             domain: str = AUTO, direction: str | None = None,
             query: retrieve.QueryIdentity = retrieve.QueryIdentity()) -> dict[str, Any]:
        """Identify the domain if asked to, then search that domain's index."""
        info = encoder.info.to_dict()
        vector = encoder.encode_images([image])[0] if image is not None else None
        choice: dict[str, Any] = {"domain": domain, "reason": "chosen by the user",
                                  "shares": None}
        if domain == AUTO:
            if vector is None:
                raise MultiDomainError("automatic domain choice needs an image; name the domain")
            path = self.retriever_dir() / "domain_head.json"
            if not path.is_file():
                raise MultiDomainError("the domain head is missing; run the index command")
            decision = identify.decide(identify.load(path, info), vector)
            choice = {"domain": decision.domain, "reason": decision.reason,
                      "shares": dict(decision.shares)}
            if decision.domain is None:
                return {"domain": None, "domain_choice": choice, "retrieval": None}
            domain = decision.domain
        elif domain != UNIFIED and domain not in self.config.domains:
            raise MultiDomainError(f"unknown domain {domain!r}; choose from "
                                   f"{', '.join([*self.config.domains, UNIFIED])}")
        index = self.domain_index(domain)
        require_same_encoder(info, index.meta["encoder"])
        settings = self.settings(domain, index)
        direction = direction or settings.direction
        if direction not in retrieve.DIRECTIONS:
            raise MultiDomainError(f"unknown direction {direction!r}")
        if retrieve.DIRECTIONS[direction][0] == "text":
            if not (text or "").strip():
                raise MultiDomainError(f"{direction} needs a text to search with")
            vector = encoder.encode_texts([text or ""])[0]
        elif vector is None:
            raise MultiDomainError(f"{direction} needs an image")
        return {"domain": domain, "domain_choice": choice, "encoder": info,
                "retrieval": retrieve.search(index, vector, encoder.info.logit_scale, settings,
                                             direction=direction, query=query)}

    # -------------------------------------------------------------- generation
    def generator_paths(self) -> dict[str, Path]:
        """The three configured files. Checked before the slow search, not after it."""
        setup = self.config.generator
        if missing := [k for k in ("server", "model", "projector") if not setup.get(k)]:
            raise ConfigProblem(f"generator.{', generator.'.join(missing)} not configured")
        paths = {k: Path(setup[k]) for k in ("server", "model", "projector")}
        for path in paths.values():
            if not path.is_file():
                raise MultiDomainError(f"not found: {path}")
        return paths

    @contextlib.contextmanager
    def generator(self, log: Path) -> Iterator[Backend]:
        """The Qwen3-VL server for as long as the block runs."""
        setup, paths = self.config.generator, self.generator_paths()
        digests = {}
        for key, file in zip(("model", "projector"), SOURCES["qwen3-vl-4b"].files):
            digests[key] = sha256_cached(paths[key])
            if digests[key] != file.sha256 and not setup.get("allow_other_model"):
                raise MultiDomainError(f"{paths[key]} is not the published {file.name}")
        identity = {"model": paths["model"].name, "model_sha256": digests["model"],
                    "projector_sha256": digests["projector"], "server": str(paths["server"]),
                    "published_model": not setup.get("allow_other_model")}
        with QwenServer(paths["server"], paths["model"], paths["projector"], log,
                        identity=identity, gpu_layers=setup.get("gpu_layers"),
                        cpu_only=bool(setup.get("cpu_only"))) as server:
            yield server

    def _backend(self, backend: Backend | None, folder: Path) -> Any:
        return contextlib.nullcontext(backend) if backend is not None \
            else self.generator(folder / "llama-server.log")

    def answer(self, image: Any, question: str, *, domain: str = AUTO,
               conditions: Sequence[str] = (NO_RAG, RAG), direction: str | None = None,
               query: retrieve.QueryIdentity = retrieve.QueryIdentity(),
               progress: Callable[[str], None] | None = None, backend: Backend | None = None,
               **options: Any) -> dict[str, Any]:
        """One uploaded image: search with the encoder, free it, then run the generator."""
        progress = progress or self.say
        folder = self.run_dir("answer")
        record: dict[str, Any] = {"schema": "mmed.answer/1", "question": question,
                                  "created": utc_now(), "folder": str(folder), "answers": {}}
        try:
            if conditions and backend is None:
                self.generator_paths()
            progress("Searching the corpus")
            with self.load_encoder(**options) as encoder:
                record |= self.find(encoder, image=image, text=question, domain=domain,
                                    direction=direction, query=query)
            if record["domain"] is None or not conditions:
                return record
            kind = record["domain"]
            if kind == UNIFIED:                 # what most of the found records are
                names = [c["domain"] for c in record["retrieval"]["candidates"]]
                kind = max(DOMAINS, key=names.count)
            progress("Loading Qwen3-VL")
            with self._backend(backend, folder) as server:
                record["generator"] = dict(server.identity)
                for condition in conditions:
                    progress("Answering with retrieval" if condition == RAG
                             else "Answering without retrieval")
                    record["answers"][condition] = generate(
                        server, image, question, kind,
                        record["retrieval"] if condition == RAG else None)
            record["memory"] = _peaks(server)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            write_json(folder / "answer.json", record)
        return record

    # -------------------------------------------------------------- evaluation
    def environment(self) -> dict[str, Any]:
        return {"python": platform.python_version(), "platform": platform.platform(),
                "ram_mib": ram_mib(), "gpu": gpu(), "peak_ram_mib": process_peak_mib()}

    def held_out(self, domain: str, split: str, count: int) -> list[tuple[int, UnifiedRecord,
                                                                          Part]]:
        """``count`` records of a split, spread over the diagnoses, always the same ones."""
        classes: dict[str, dict[str, Any]] = {}
        for name in self.config.domains[domain]:
            part = self.part(name)
            for i, record in enumerate(part.records):
                if record.split == split:
                    classes.setdefault(record.diagnosis or "", {})[record.record_id] = \
                        (i, record, part)
        return in_turn(classes, count, DEFAULT_SEED)

    def diagnoses(self, domain: str) -> list[str]:
        return sorted({r["diagnosis"] for r in self.domain_index(domain).rows if r["diagnosis"]})

    @staticmethod
    def _identity(record: UnifiedRecord, part: Part) -> retrieve.QueryIdentity:
        return retrieve.QueryIdentity(
            record.record_id, part.split_manifest["assignments"][record.record_id]["group"],
            record.image_checksum, record.original_text)

    def evaluate_retrieval(self, split: str = "test") -> dict[str, Any]:
        """Domain indexes and the unified index on held-out queries. No model is loaded."""
        folder = self.run_dir("retrieval")
        result: dict[str, Any] = {"schema": "mmed.retrieval-eval/1", "split": split,
                                  "created": utc_now(), "datasets": {}}
        unified = (self.index_dir(UNIFIED) / INDEX_META).is_file()
        for domain, names in self.config.domains.items():
            index = self.domain_index(domain)
            result["encoder"] = index.meta["encoder"]
            for name in names:
                part = self.part(name)
                chosen = [i for i, r in enumerate(part.records) if r.split == split]
                records = [part.records[i] for i in chosen]
                groups = {r: a["group"] for r, a in part.split_manifest["assignments"].items()}
                images, texts = part.images[chosen], part.texts[chosen]
                entry = {
                    "domain": domain, "substitute_data": part.substitute,
                    "split_manifest_sha256": part.split_manifest["sha256"],
                    "own_text": evaluate.paired_retrieval(records, images, texts),
                    "domain_index": evaluate.corpus_retrieval(
                        index, records, groups, images, texts)}
                if unified:
                    everything = self.domain_index(UNIFIED)
                    entry["unified_index"] = evaluate.corpus_retrieval(
                        everything, records, groups, images, texts)
                    entry["unified_index_same_domain"] = evaluate.corpus_retrieval(
                        everything, records, groups, images, texts, by="domain")
                result["datasets"][name] = entry
        result["environment"] = self.environment()
        write_json(folder / "retrieval.json", result)
        return {**result, "folder": str(folder)}

    def benchmark(self, *, split: str = "val", batch_size: int = 8, **options: Any
                  ) -> dict[str, Any]:
        """Load, both towers, similarities, retrieval, time and memory of one encoder.

        Run it in a process of its own, so that the peak memory is this encoder's alone.
        Validation records only: choosing by the test split would use it up.
        """
        import numpy

        before, card = process_peak_mib(), gpu()
        clock = time.perf_counter()
        encoder = self.load_encoder(**options)
        load_seconds = time.perf_counter() - clock
        spent = {"images": 0.0, "texts": 0.0}
        blocks: list[tuple[str, Any, Any]] = []
        retrieval, similarity, digest = {}, {}, hashlib.sha256()
        cut, substitute = 0, False

        def timed(side: str, encode: Callable[[list[Any]], Any], items: list[Any]) -> Any:
            clock = time.perf_counter()
            rows = encode(items)
            spent[side] += time.perf_counter() - clock
            return rows

        for domain, names in self.config.domains.items():
            records, images, texts = [], [], []
            for name in names:
                chosen, _, report = load_prepared(self.prepared_dir(name))
                chosen = [r for r in chosen if r.split == split]
                substitute |= report["substitute"]
                for i in range(0, len(chosen), batch_size):
                    batch = chosen[i:i + batch_size]
                    images.append(timed("images", encoder.encode_images,
                                        [load_image(self.root(name), r.image_path)
                                         for r in batch]))
                    texts.append(timed("texts", encoder.encode_texts,
                                       [embedding_text(r) for r in batch]))
                records += chosen
            words = [embedding_text(r) for r in records]
            cut += encoder.count_cut(words)
            digest.update("".join(f"{r.record_id}{r.image_checksum}" for r in records).encode())
            a, b = numpy.concatenate(images), numpy.concatenate(texts)
            blocks.append((domain, a, b))
            retrieval[domain] = evaluate.paired_retrieval(records, a, b)
            scores, same = a @ b.T, numpy.array([[x == y for y in words] for x in words])
            similarity[domain] = {
                "own_text": float(scores[same].mean()),
                "other_text": float(scores[~same].mean()) if (~same).any() else None}
        owner = numpy.concatenate([[d] * len(a) for d, a, _ in blocks])
        nearest = owner[(numpy.concatenate([a for _, a, _ in blocks])
                         @ numpy.concatenate([b for *_, b in blocks]).T).argmax(1)]
        allocated = None
        if encoder.info.device == "cuda":
            import torch

            allocated = torch.cuda.max_memory_allocated() // 2**20
        path = Path(encoder.info.checkpoint)
        result = {
            "schema": "mmed.benchmark/1", "status": "measured", "encoder": encoder.info.to_dict(),
            "split": split, "records": len(owner), "records_digest": digest.hexdigest(),
            "substitute_data": substitute, "retrieval": retrieval, "similarity": similarity,
            "nearest_text_is_from_the_right_domain": float((nearest == owner).mean()),
            "texts_cut": cut, "load_seconds": round(load_seconds, 2),
            "ms_per_image": round(1000 * spent["images"] / len(owner), 1),
            "ms_per_text": round(1000 * spent["texts"] / len(owner), 1),
            "peak_ram_mib": process_peak_mib(), "peak_ram_before_loading_mib": before,
            "gpu_peak_allocated_mib": allocated, "gpu_before": card, "gpu_after": gpu(),
            "weights_bytes": path.stat().st_size if path.is_file() else sum(
                p.stat().st_size for p in path.glob("*.onnx")),
            "vector_bytes_per_record": 2 * 4 * encoder.info.dim,
            "environment": self.environment(), "created": utc_now()}
        encoder.close()
        write_json(self.home / "benchmark" / f"{self.encoder_name}.json", result)
        return result

    def benchmark_failed(self, reason: str) -> None:
        """Keep the failure in the table, but never over a measurement that worked."""
        path = self.home / "benchmark" / f"{self.encoder_name}.json"
        if not (path.is_file() and read_json(path)["status"] == "measured"):
            write_json(path, {"schema": "mmed.benchmark/1", "status": "not measured",
                              "reason": reason, "created": utc_now()})

    def _benchmarks(self) -> dict[str, Any]:
        return {p.stem: read_json(p) for p in sorted((self.home / "benchmark").glob("*.json"))
                if p.name != COMPARISON}

    def compare(self) -> dict[str, Any]:
        """Choose among the encoders measured so far, for this data."""
        results = self._benchmarks()
        if not results:
            raise MultiDomainError("no encoder has been benchmarked yet")
        chosen = evaluate.compare_encoders(results)
        chosen["substitute_data"] = any(r.get("substitute_data") for r in results.values())
        if chosen["substitute_data"]:
            chosen["note"] = ("measured on substitute data; repeat it on the main datasets "
                              "before relying on the choice")
        chosen["created"] = utc_now()
        write_json(self.home / "benchmark" / COMPARISON, chosen)
        return chosen

    def evaluate_answers(self, *, split: str = "test", per_domain: int = 5,
                         backend: Backend | None = None, **options: Any) -> dict[str, Any]:
        """The same held-out images and questions with and without retrieval."""
        folder = self.run_dir("answers")
        cases: list[dict[str, Any]] = []
        with self.load_encoder(**options) as encoder:
            info = encoder.info.to_dict()
            for domain in self.config.domains:
                for _, record, part in self.held_out(domain, split, per_domain):
                    task = evaluate.question_for(record, self.diagnoses(domain))
                    found = self.find(
                        encoder, image=load_image(Path(part.root), record.image_path),
                        text=task["question"], domain=domain, query=self._identity(record, part))
                    cases.append({
                        "record_id": record.record_id, "domain": domain, "split": split,
                        "dataset": record.dataset, "root": part.root,
                        "image_path": record.image_path, "task": task,
                        "retrieval": found["retrieval"], "answers": {}, "scores": {},
                        "errors": {}})
        if not cases:
            raise MultiDomainError(f"there is no {split} record")
        write_jsonl(folder / "retrievals.jsonl", cases)
        with self._backend(backend, folder) as server:
            for number, case in enumerate(cases, 1):
                self.say(f"{number} of {len(cases)}: {case['record_id']}")
                image = load_image(Path(case["root"]), case["image_path"])
                for condition in (NO_RAG, RAG):
                    try:
                        result = generate(server, image, case["task"]["question"], case["domain"],
                                          case["retrieval"] if condition == RAG else None)
                        case["answers"][condition] = result
                        case["scores"][condition] = evaluate.score_answer(result, case["task"])
                    except M1Error as exc:       # one failed answer is recorded, not fatal
                        case["errors"][condition] = f"{type(exc).__name__}: {exc}"
                with open(folder / "cases.jsonl", "a", encoding="utf-8", newline="\n") as out:
                    out.write(_line(case))
            identity = dict(server.identity)
        summary = {
            "schema": "mmed.answer-eval/1", "split": split, "encoder": info,
            "generator": identity, "memory": _peaks(server), "created": utc_now(),
            "all": evaluate.summarise(cases),
            "domains": {d: evaluate.summarise([c for c in cases if c["domain"] == d])
                        for d in self.config.domains},
            "indexes": {d: self.domain_index(d).meta["files"] for d in self.config.domains},
            "splits": {n: self.part(n).split_manifest["sha256"] for n in self.datasets()},
            "retrieval_settings": {d: dict(self.config.retrieval.get(d, {}))
                                   for d in self.config.domains},
            "environment": self.environment()}
        write_json(folder / "summary.json", summary)
        return {**summary, "folder": str(folder)}

    def preference_data(self, *, per_domain: int = 5, backend: Backend | None = None,
                        **options: Any) -> dict[str, Any]:
        """Preference pairs from training images whose recorded label can be checked."""
        folder = self.run_dir("preference")
        cases, images = [], {}
        with self.load_encoder(**options) as encoder:
            for domain in self.config.domains:
                for row, record, part in self.held_out(domain, "train", per_domain):
                    task = evaluate.question_for(record, self.diagnoses(domain))
                    others = [i for i, r in enumerate(part.records)
                              if r.split == "train" and r.diagnosis != record.diagnosis]
                    if task["kind"] not in ("yes_no", "choice") or not others:
                        continue
                    other = part.records[preference.least_similar(
                        part.images[row], part.images, others)]
                    root = Path(part.root)
                    image = load_image(root, record.image_path)
                    found = self.find(encoder, image=image, domain=domain,
                                      query=self._identity(record, part))["retrieval"]
                    images[record.record_id] = (image, diffusion_noise(
                        load_image(root, other.image_path), step=preference.NOISE_STEP, seed=row))
                    cases.append({
                        "record_id": record.record_id, "domain": domain, "split": record.split,
                        "image_path": record.image_path, "unrelated": other.image_path,
                        "noise_seed": row, "task": task, "retrieval": found,
                        "retrieved": [i for r in shown_records(found) for i in r["record_ids"]]})
        if not cases:
            raise MultiDomainError("no training record has a label that an answer can be "
                                   "checked against")
        with self._backend(backend, folder) as server:
            pairs, stats = preference.collect(cases, lambda case, noised, records: generate(
                server, images[case["record_id"]][noised], case["task"]["question"],
                case["domain"], case["retrieval"] if records else None))
            identity = dict(server.identity)
        write_jsonl(folder / "pairs.jsonl", pairs)
        report = {"schema": preference.SCHEMA, "counts": stats, "generator": identity,
                  "training": "not run; this is data only", "created": utc_now()}
        write_json(folder / "report.json", report)
        return {**report, "folder": str(folder)}

    # ------------------------------------------------------------------ status
    def status(self) -> dict[str, Any]:
        """What exists on this machine, read from the files themselves."""
        domains: dict[str, Any] = {}
        for domain, names in self.config.domains.items():
            datasets = {}
            for name in names:
                report = self.prepared_dir(name) / "prepare_report.json"
                datasets[name] = {
                    "source_files": self.root(name).is_dir(),
                    "records": read_json(report)["records"] if report.is_file() else 0,
                    "substitute": ADAPTERS[name].substitute,
                    "embedded": (self.embeddings_dir(name) / "embeddings.json").is_file()}
            meta = self.index_dir(domain) / INDEX_META
            index = read_json(meta) if meta.is_file() else None
            domains[domain] = {"datasets": datasets, "index": index and {
                k: index[k] for k in ("count", "created", "substitute_data", "text_types")}}
        return {
            "home": str(self.home), "encoder": self.encoder_name, "domains": domains,
            "missing_domains": [d for d in DOMAINS if d not in domains],
            "unified_index": (self.index_dir(UNIFIED) / INDEX_META).is_file(),
            "domain_head": (self.retriever_dir() / "domain_head.json").is_file(),
            "benchmarks": {n: r["status"] for n, r in self._benchmarks().items()},
            "generator": {k: bool(v := self.config.generator.get(k)) and Path(v).is_file()
                          for k in ("server", "model", "projector")}}


def _peaks(server: Any) -> dict[str, Any] | None:
    return getattr(getattr(server, "memory", None), "peaks", None)


def _line(value: Mapping[str, Any]) -> str:
    import json

    return json.dumps(value, ensure_ascii=False) + "\n"
