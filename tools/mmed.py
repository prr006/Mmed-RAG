"""Four-domain MMed-RAG: one command for every stage.

    python tools/mmed.py manifest                      what can be downloaded, as JSON
    python tools/mmed.py acquire SOURCE                download one source, or continue it
    python tools/mmed.py check-model SOURCE FOLDER     check files you already have
    python tools/mmed.py prepare [DATASET ...]         records, splits, leakage checks
    python tools/mmed.py duplicates                    the same picture in two datasets
    python tools/mmed.py benchmark-duplicates DATASET  fast duplicate search against the reference
    python tools/mmed.py benchmark                     measure one encoder (--encoder)
    python tools/mmed.py compare                       choose between the measured encoders
    python tools/mmed.py embed                         vectors for all datasets
    python tools/mmed.py index                         FAISS indexes, thresholds, domain head
    python tools/mmed.py search --image FILE           evidence only, no language model
    python tools/mmed.py answer --image FILE --question TEXT
    python tools/mmed.py eval-retrieval
    python tools/mmed.py eval-answers                  RAG against no RAG
    python tools/mmed.py preference                    preference pairs from training images
    python tools/mmed.py status

Settings come from mmed.toml in the project folder, or --config, or MMED_CONFIG.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from m1.data.schema import M1Error  # noqa: E402
from m1.multidomain import acquire  # noqa: E402
from m1.multidomain.images import decode, image_checksum  # noqa: E402
from m1.multidomain.prepare import DEFAULT_LIMIT, DEFAULT_SEED, describe, recheck  # noqa: E402
from m1.multidomain.project import AUTO, CONFIG_NAME, Project, load_config  # noqa: E402
from m1.multidomain.retrieve import DIRECTIONS, QueryIdentity  # noqa: E402


def show(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    top.add_argument("--config", type=Path,
                     default=Path(os.environ.get("MMED_CONFIG", ROOT / CONFIG_NAME)))
    top.add_argument("--encoder", help="another encoder than the configured one")
    commands = top.add_subparsers(dest="command", required=True)

    def add(name: str, *, model: bool = False) -> argparse.ArgumentParser:
        sub = commands.add_parser(name)
        if model:
            sub.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
            sub.add_argument("--dtype", choices=("auto", "float16", "float32"), default="auto")
        return sub

    def amount(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
        sub.add_argument("--seed", type=int, default=DEFAULT_SEED)

    add("manifest").add_argument("--out", type=Path)
    sub = add("acquire")
    sub.add_argument("source", choices=sorted(acquire.SOURCES))
    sub.add_argument("--to", type=Path, help="folder; by default under home")
    amount(sub)
    sub = add("check-model")
    sub.add_argument("source", choices=sorted(n for n, s in acquire.SOURCES.items() if s.files))
    sub.add_argument("folder", type=Path)
    sub = add("prepare")
    sub.add_argument("dataset", nargs="*")
    amount(sub)
    sub.add_argument("--exhaustive", action="store_true",
                     help="compare every pair of images with the slow reference method")
    add("recheck").add_argument("dataset", nargs="*")
    add("duplicates")
    sub = add("benchmark-duplicates")
    sub.add_argument("dataset")
    sub.add_argument("--sizes", type=int, nargs="+", default=[100, 200, 400])
    sub.add_argument("--reference-up-to", type=int, default=400,
                     help="largest sample that the slow reference method also searches")
    sub.add_argument("--seed", type=int, default=DEFAULT_SEED)
    sub.add_argument("--diagnostics", action="store_true",
                     help="also save every pair and group; the fingerprint store is only read")
    sub.add_argument("--largest", type=int, default=10,
                     help="groups that --diagnostics describes in full")
    add("benchmark", model=True).add_argument("--batch-size", type=int, default=8)
    add("compare")
    sub = add("embed", model=True)
    sub.add_argument("dataset", nargs="*")
    sub.add_argument("--batch-size", type=int, default=16)
    add("index").add_argument("--no-unified", action="store_true",
                              help="leave out the index over all domains")
    for name in ("search", "answer"):
        sub = add(name, model=True)
        sub.add_argument("--image", type=Path, required=name == "answer")
        sub.add_argument("--domain", default=AUTO,
                         help="auto, radiology, ophthalmology, pathology, dermatology or all")
        sub.add_argument("--direction", choices=tuple(DIRECTIONS))
        if name == "search":
            sub.add_argument("--text")
        else:
            sub.add_argument("--question", required=True)
            sub.add_argument("--only", choices=("rag", "no_rag"))
    add("eval-retrieval").add_argument("--split", choices=("val", "test"), default="test")
    sub = add("eval-answers", model=True)
    sub.add_argument("--split", choices=("val", "test"), default="test")
    sub.add_argument("--per-domain", type=int, default=5)
    add("preference", model=True).add_argument("--per-domain", type=int, default=5)
    add("status")
    return top


def upload(path: Path) -> tuple[Any, QueryIdentity]:
    """A picture from disk, and its checksum so that a copy in the corpus is not 'found'."""
    if not path.is_file():
        raise M1Error(f"no image at {path}")
    return decode(path), QueryIdentity(image_checksum=image_checksum(path.parent, path.name))


def print_evidence(found: dict[str, Any]) -> None:
    print(f"domain: {found['domain'] or 'not recognised'} ({found['domain_choice']['reason']})")
    if not found["retrieval"]:
        print("Name the domain with --domain to search anyway.")
        return
    r = found["retrieval"]
    for c in r["candidates"]:
        mark = f"[{c['shown_as']}]" if c["shown_as"] else "    "
        print(f"{mark} {c['score']:.3f}  {c['record_id']}  ({c['text_type']}, {c['license']})")
        print(f"       {c['snippet'][:160]}")
    print(r["selection"]["explanation"])
    print(f"evidence: {r['evidence']['status']}; uncertainty {r['evidence']['uncertainty']}")
    for warning in r["evidence"]["warnings"]:
        print(f"warning: {warning}")
    if r["index"]["substitute_data"]:
        print("warning: this index holds substitute data, not the project's main dataset.")
    print(f"scores: {r['score_note']}")


def run(args: argparse.Namespace) -> int:
    if args.command == "manifest":
        text = json.dumps(acquire.manifest(), indent=2, ensure_ascii=False) + "\n"
        if args.out:
            args.out.write_text(text, encoding="utf-8", newline="\n")
        else:
            print(text, end="")
        return 0
    if args.command == "check-model":
        show(acquire.verify_files(args.source, args.folder))
        return 0
    project = Project(load_config(args.config), encoder=args.encoder)
    placement = {k: v for k in ("device", "dtype")
                 if (v := getattr(args, k, None)) not in (None, "auto")}

    if args.command == "acquire":
        kind = "raw" if acquire.SOURCES[args.source].role == "dataset" else "models"
        show(acquire.acquire(args.source, args.to or project.home / kind / args.source,
                             limit=args.limit, seed=args.seed))
    elif args.command == "prepare":
        for name in args.dataset or project.datasets():
            print(describe(project.prepare(name, limit=args.limit, seed=args.seed,
                                           exhaustive=args.exhaustive)))
    elif args.command == "recheck":
        problems = [p for name in args.dataset or project.datasets()
                    for p in recheck(project.prepared_dir(name), project.root(name))]
        print("\n".join(problems) or "all images are present, unchanged and readable")
        return int(bool(problems))
    elif args.command == "duplicates":
        found = project.duplicates()
        for one, other, score in found["pairs"]:
            print(f"{score:.3f}  {one}  {other}")
        print(f"{len(found['pairs'])} pairs between {len(found['sources'])} datasets; "
              f"{len(found['set_aside'])} records are tied to a held-out record of another one")
    elif args.command == "benchmark-duplicates":
        result = project.benchmark_duplicates(args.dataset, args.sizes, seed=args.seed,
                                              reference_up_to=args.reference_up_to,
                                              diagnostics=args.diagnostics, largest=args.largest)
        print(f"saved in {result['folder']}")
        return int(any(s["reference"] and not s["reference"]["identical_result"]
                       for s in result["sizes"]))
    elif args.command == "benchmark":
        try:
            result = project.benchmark(batch_size=args.batch_size, **placement)
        except (M1Error, RuntimeError, OSError) as exc:
            project.benchmark_failed(f"{type(exc).__name__}: {exc}")
            raise M1Error(f"{project.encoder_name} was not measured: {exc}") from exc
        for entry in result["retrieval"].values():       # the long lists stay in the file
            for direction in ("image_to_text", "text_to_image"):
                entry[direction].pop("reciprocal_ranks")
        show(result)
    elif args.command == "compare":
        show(project.compare())
    elif args.command == "embed":
        for name, meta in project.embed(args.dataset or None, batch_size=args.batch_size,
                                        **placement).items():
            print(f"{name}: {meta['state']['rows']} records x {meta['state']['dim']}, "
                  f"{meta['texts_cut']} texts cut, {meta['seconds_this_run']} s, "
                  f"peak RAM {meta['peak_ram_mib']} MB")
    elif args.command == "index":
        result = project.index(unified=not args.no_unified)
        for name, meta in result["indexes"].items():
            print(f"{name}: {meta['count']} records {meta['datasets']}")
        for split, scores in result.get("domain_identification", {}).items():
            print(f"domain identification, {split}: {scores['accuracy']:.3f} of {scores['n']}, "
                  f"{scores['refused']} refused")
        for name, scores in result.get("min_scores", {}).items():
            s = scores["image_to_text"]
            print(f"lowest useful score, {name}: {s['min_score']:.3f}; "
                  f"{s['right_domain_best_match_passes']:.0%} of validation images pass it")
    elif args.command == "search":
        image, query = upload(args.image) if args.image else (None, QueryIdentity())
        with project.load_encoder(**placement) as encoder:
            print_evidence(project.find(encoder, image=image, text=args.text, domain=args.domain,
                                        direction=args.direction, query=query))
    elif args.command == "answer":
        image, query = upload(args.image)
        record = project.answer(
            image, args.question, domain=args.domain, direction=args.direction, query=query,
            conditions=(args.only,) if args.only else ("no_rag", "rag"), **placement)
        print_evidence(record)
        for name, answer in record["answers"].items():
            print(f"\n--- {name} ({answer['seconds']} s)\n{answer['raw']}\n{answer['disclaimer']}")
        print(f"\nsaved in {record['folder']}")
    elif args.command == "eval-retrieval":
        result = project.evaluate_retrieval(args.split)
        for name, entry in result["datasets"].items():
            own = entry["own_text"]["image_to_text"]
            print(f"{name}: finds its own text MRR {own['mrr']:.3f}, recall@5 "
                  f"{own['recall@5']:.3f} of {own['candidates']}")
            for index in ("domain_index", "unified_index", "unified_index_same_domain"):
                same = entry.get(index, {}).get("image_to_text")
                if same:
                    print(f"    {index}: precision@5 {same['precision@5']:.3f} (chance "
                          f"{same['chance_precision']:.3f}), nDCG@5 {same['ndcg@5']:.3f}")
        print(f"saved in {result['folder']}")
    elif args.command == "eval-answers":
        result = project.evaluate_answers(split=args.split, per_domain=args.per_domain,
                                          **placement)
        show({k: result[k] for k in ("all", "domains", "memory", "folder")})
    elif args.command == "preference":
        show(project.preference_data(per_domain=args.per_domain, **placement))
    else:
        show(project.status())
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):               # captions hold characters cp1252 lacks
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        return run(parser().parse_args(argv))
    except (M1Error, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("stopped; run the same command again to continue", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
