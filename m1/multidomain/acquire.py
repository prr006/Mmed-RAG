"""What has to be downloaded, from where, under which licence, and how it is checked.

Every download resumes. Files with a published size and SHA-256 (or Git object id) are
checked against it; for the rest the SHA-256 is recorded when they arrive. PMC-OA's images
are one 22.7 GB archive, so only its table of contents and the chosen members are read.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import struct
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from m1.embedding import rn50
from m1.inference import medgemma
from m1.multidomain.adapters import _csv, isic_diagnosis, pmc_ids, usable_covid
from m1.multidomain.schema import (
    MultiDomainError, keep_old, read_json, read_jsonl, write_json, write_jsonl,
)

MANIFEST_SCHEMA = "mmed.acquisition/1"
CHECKED_ON = "2026-12-23"


class AcquireError(MultiDomainError):
    """A download failed, is incomplete, or is not the file that was asked for."""


@dataclass(frozen=True)
class RemoteFile:
    name: str
    url: str
    size: int | None = None
    sha256: str | None = None
    #: Git object id, for small files whose publisher gives no SHA-256.
    git_sha1: str | None = None


@dataclass(frozen=True)
class Source:
    id: str
    role: str                 # dataset | encoder | generator | runtime
    title: str
    homepage: str
    license: str
    license_url: str
    method: str               # files | pmc-oa | isic | git | existing | iu-ingest
    domain: str | None = None
    status: str = ""
    account_needed: bool = False
    download_bytes: int | None = None
    files: tuple[RemoteFile, ...] = ()
    repository: str | None = None
    commit: str | None = None
    substitute: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)


def _hf(repo: str, revision: str, files: Iterable[tuple]) -> tuple[RemoteFile, ...]:
    base = f"https://huggingface.co/{repo}/resolve/{revision}/"
    return tuple(RemoteFile(name, base + name, size, **check) for name, size, check in files)


def _pinned(file: medgemma.PinnedFile) -> RemoteFile:
    return RemoteFile(file.name, file.url, file.size, file.sha256)


_HAI = "Health AI Developer Foundations terms (accept them on Hugging Face first)"
_HAI_URL = "https://developers.google.com/health-ai-developer-foundations/terms"

PMC_JSONL = "pmc_oa.jsonl"
PMC_ZIP = "images.zip"

SOURCES: dict[str, Source] = {s.id: s for s in (
    Source(
        "medsiglip-448", "encoder", "MedSigLIP-448",
        "https://huggingface.co/google/medsiglip-448", _HAI, _HAI_URL, "files",
        status="LEGACY: Google's repository says so since 2026-12-13 and points to "
               "EmbeddingGemma for biomedicine for new work; the weights stay available",
        account_needed=True, download_bytes=3_516_510_000,
        files=_hf("google/medsiglip-448", "9cea28a1a1195f665105faa6e8544c112fd960a4", [
            ("model.safetensors", 3_513_309_984, {"sha256":
                "3e1722b8100cca8b87cfe16e42140737aa6d312854e9e6bc24dff6db70e21d72"}),
            ("spiece.model", 798_330, {"sha256":
                "1e5036bed065526c3c212dfbe288752391797c4bb1a284aa18c9a0b23fcaf8ec"}),
            ("config.json", 879, {"git_sha1": "24cb961fcf9807281860ea6dd9a0294f78924512"}),
            ("preprocessor_config.json", 360,
             {"git_sha1": "fd9a857d8de35f6a38e6c6d1678335bd420c64bb"}),
            ("special_tokens_map.json", 455,
             {"git_sha1": "77fa77122073e6bd9b0f50a5a07117a373d6dc28"}),
            ("tokenizer.json", 2_399_357,
             {"git_sha1": "6d6fd0bd6cc263099dc98e4fa383f90c9baa3521"}),
            ("tokenizer_config.json", 809,
             {"git_sha1": "4df9a5f8d3e8ef7e08cdc0ac5bf1cc9ef0e4eef7"}),
        ]),
        notes=("reads at most 64 text tokens, so longer reports are cut",
               "PMC-OA is reported to be among its training data; its PMC-OA scores may be "
               "flattered (third-party statement, not checked)")),
    Source(
        "biomedclip", "encoder", "BiomedCLIP",
        "https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        "MIT", "https://huggingface.co/microsoft/"
        "BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/blob/main/LICENSE.md", "files",
        status="available", download_bytes=784_611_000,
        files=_hf("microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                  "9f341de24bfb00180f1b847274256e9b65a3a32e", [
            ("open_clip_pytorch_model.bin", 783_705_670, {"sha256":
                "52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be"}),
            ("open_clip_config.json", 707,
             {"git_sha1": "127246c8e2bdbec4fff72874d2814f92ac77a403"}),
            ("special_tokens_map.json", 125,
             {"git_sha1": "a8b3208c2884c4efb86e49300fdd3dc877220cdf"}),
            ("tokenizer.json", 679_168,
             {"git_sha1": "12dad549bdbaebc16053beef12821e667968ec20"}),
            ("tokenizer_config.json", 394,
             {"git_sha1": "42046bd361a033a24264dc41de1fe6cafd68072f"}),
            ("vocab.txt", 225_062, {"git_sha1": "9d65c8495e044c70ce1a30e2ae8e2f0b3738dbae"}),
        ]),
        notes=("trained on figures from PubMed Central, so its PMC-OA scores may be flattered",)),
    Source(
        "rn50-cc12m", "encoder", "RN50-CC12M (existing pipeline)",
        "https://huggingface.co/thaottn/OpenCLIP-resnet50-CC12M",
        "none stated in this project's records; check the model page",
        "https://huggingface.co/thaottn/OpenCLIP-resnet50-CC12M", "files",
        status="already on the laptop; general photographs, no medical training",
        download_bytes=rn50.CHECKPOINT_BYTES,
        files=(RemoteFile(rn50.CHECKPOINT_NAME, rn50.CHECKPOINT_URL, rn50.CHECKPOINT_BYTES,
                          rn50.CHECKPOINT_SHA256),)),
    Source(
        "qwen3-vl-4b", "generator", "Qwen3-VL-4B-Instruct GGUF",
        "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF", "Apache-2.0",
        "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF", "files",
        status="reported to be on the laptop already", download_bytes=2_951_255_968,
        files=_hf("Qwen/Qwen3-VL-4B-Instruct-GGUF",
                  "1cd86afb9a95c410a6038ab3b40d8b578c892266", [
            ("Qwen3VL-4B-Instruct-Q4_K_M.gguf", 2_497_281_664, {"sha256":
                "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a"}),
            ("mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf", 453_974_304, {"sha256":
                "30ba2c7dd3127a4561b6cba9d13d0f711c91bdb38742e2f56d73c8cb596bd06d"}),
        ]),
        notes=("a general model, not trained for medicine",)),
    Source(
        "llama-b13649", "runtime", "llama.cpp b13649, Windows Vulkan",
        "https://github.com/ggml-org/llama.cpp/releases/tag/b13649", "MIT",
        "https://github.com/ggml-org/llama.cpp/blob/master/LICENSE", "files",
        status="reported to be on the laptop already", download_bytes=31_158_618,
        files=(RemoteFile(
            "llama-b13649-bin-win-vulkan-x64.zip",
            "https://github.com/ggml-org/llama.cpp/releases/download/b13649/"
            "llama-b13649-bin-win-vulkan-x64.zip", 31_158_618,
            "f9df44cb91b6fb903ef6741c69f376ae4b383eca11d2515a6f1bc06a4a5a0a79"),)),
    Source(
        "iu-xray", "dataset", "IU-Xray / Open-i", "https://openi.nlm.nih.gov/faq",
        "CC BY-NC-ND 4.0 (collection statement)", "https://openi.nlm.nih.gov/faq",
        "iu-ingest", domain="radiology",
        status=f"the site showed a maintenance page on {CHECKED_ON}; retry later",
        notes=("images: python tools\\iu_ingest.py --data-root <root> --annotations-root "
               "vendor\\upstream\\data",
               "annotations: the MMed-RAG repository's data/ folder at the commit in vendor/PIN",
               "do not pass the images on (NLM request)")),
    Source(
        "fairvlmed", "dataset", "Harvard-FairVLMed, the project's 10,000 records",
        "https://github.com/Harvard-Ophthalmology-AI-Lab/FairCLIP", "CC BY-NC-ND 4.0",
        "https://github.com/Harvard-Ophthalmology-AI-Lab/FairCLIP", "existing",
        domain="ophthalmology", status="already on the laptop; used in place, never changed",
        notes=("this is the published 10,000-record release this project already holds",)),
    Source(
        "pmc-oa-pathology", "dataset", "PMC-OA, histology figures only",
        "https://huggingface.co/datasets/axiong/pmc_oa",
        "each article's own licence, looked up at Europe PMC and stored per record",
        "https://www.ncbi.nlm.nih.gov/pmc/tools/openftlist/", "pmc-oa", domain="pathology",
        status="available", download_bytes=750_000_000,
        files=_hf("datasets/axiong/pmc_oa", "1d2296e9c022a24e82a47e524d53f0915b98c926", [
            (PMC_JSONL, 454_568_741, {"sha256":
                "05702cd5fb41ebf55a7226ca3c53e68edff4b4455224d7e6ff9d01157f5aaf23"}),
            (PMC_ZIP, 22_746_087_463, {}),
        ]),
        notes=("images.zip is never downloaded whole; the size is an estimate",
               "figures whose article has no stated licence are left out")),
    Source(
        "ham10000", "dataset", "HAM10000 from the ISIC Archive (collection 212)",
        "https://api.isic-archive.com/collections/212/", "CC BY-NC 4.0",
        "https://creativecommons.org/licenses/by-nc/4.0/", "isic", domain="dermatology",
        status=f"available; Harvard Dataverse was unavailable on {CHECKED_ON}",
        download_bytes=150_000_000,
        notes=("cite Tschandl et al., Sci. Data 5, 180161 (2018)", "size is an estimate")),
    Source(
        "covid-cxr-substitute", "dataset", "COVID-19 image data collection (X-rays)",
        "https://github.com/ieee8023/covid-chestxray-dataset",
        "per image; only images marked with a Creative Commons licence are used",
        "https://github.com/ieee8023/covid-chestxray-dataset", "git", domain="radiology",
        status="available", substitute=True,
        repository="https://github.com/ieee8023/covid-chestxray-dataset",
        commit="78543292f8b01d5e0ed1d0e15dce71949f0657bb"),
    Source(
        "hei-med-substitute", "dataset", "HEI-MED fundus photographs",
        "https://github.com/lgiancaUTH/HEI-MED", "non-commercial research use only",
        "https://github.com/lgiancaUTH/HEI-MED#conditions-of-use", "git",
        domain="ophthalmology", status="available", substitute=True,
        repository="https://github.com/lgiancaUTH/HEI-MED",
        commit="2d5b282e0f5c47d90b725855feb1f1e9f89b96eb"),
    Source(
        "melanocytic-he-substitute", "dataset", "H&E panels from ten PMC articles",
        "https://github.com/MartiHan/melanocytic_lesions_dataset",
        "each article's own licence; the repository states none for the collection",
        "https://github.com/MartiHan/melanocytic_lesions_dataset", "git", domain="pathology",
        status="available", substitute=True,
        repository="https://github.com/MartiHan/melanocytic_lesions_dataset",
        commit="8054a2bf5e15ef28c8e92d978a672dbabc7073f3"),
    Source(
        "ham10000-mirror", "dataset", "HAM10000 images from a GitHub copy",
        "https://github.com/EvilPickle-PCSHSPT/HAM10000_Dataset",
        "CC BY-NC 4.0 (the dataset's; the copy itself states none)",
        "https://creativecommons.org/licenses/by-nc/4.0/", "git", domain="dermatology",
        status="available; prefer ham10000, which is the original archive", substitute=True,
        repository="https://github.com/EvilPickle-PCSHSPT/HAM10000_Dataset",
        commit="84f67915d0d77c1c0b693d9af13db8353cd6bf78"),
)}


def manifest() -> dict[str, Any]:
    """The machine-readable acquisition manifest (``docs/acquisition_manifest.json``)."""
    return {"schema": MANIFEST_SCHEMA, "checked_on": CHECKED_ON,
            "sources": [asdict(s) for s in SOURCES.values()]}


# ------------------------------------------------------------------ downloads
def _request(url: str, start: int = 0, end: int | None = None) -> urllib.request.Request:
    request = urllib.request.Request(url, headers={"User-Agent": "mmed-rag/1"})
    if start or end is not None:
        request.add_header("Range", f"bytes={start}-{'' if end is None else end - 1}")
    token = os.environ.get("HF_TOKEN")
    if token and urllib.parse.urlsplit(url).hostname == "huggingface.co":
        # Not sent along when Hugging Face forwards the download to another host.
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return request


def download(url: str, target: Path, *, start: int = 0, end: int | None = None,
             attempts: int = 8, wait_s: float = 2.0) -> Path:
    """Download a file, or the bytes ``[start, end)`` of one, continuing a partial copy."""
    target = Path(target)
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    problem: Exception | str = "no attempt was made"
    for attempt in range(attempts):
        have = part.stat().st_size if part.is_file() else 0
        if end is not None and have >= end - start:
            break
        try:
            with urllib.request.urlopen(_request(url, start + have, end), timeout=60) as reply:
                partial = reply.status == 206
                if (start or end is not None) and not partial:
                    raise AcquireError(f"{url} does not serve parts of the file")
                expected = reply.headers.get("Content-Length")
                got = 0
                with open(part, "ab" if have and partial else "wb") as out:
                    while chunk := reply.read(1 << 20):
                        out.write(chunk)
                        got += len(chunk)
            if expected is None or got == int(expected):
                break
            problem = f"connection closed after {got} of {expected} bytes"
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and have:
                break                                    # everything is here already
            if exc.code in (401, 403):
                raise AcquireError(
                    f"{url}: access refused ({exc.code}). Accept the model's terms on its page "
                    "and set HF_TOKEN to a read token.") from None
            if exc.code == 404:
                raise AcquireError(f"{url}: not found") from None
            problem = exc
        except (OSError, http.client.HTTPException) as exc:
            problem = exc
        time.sleep(wait_s * attempt)
    else:
        raise AcquireError(f"{url}: gave up after {attempts} attempts ({problem}). "
                           "Run the command again to continue.")
    if end is not None and part.stat().st_size != end - start:
        size = part.stat().st_size
        part.unlink()
        raise AcquireError(f"{url}: got {size} bytes, expected {end - start}")
    part.replace(target)
    return target


def check_file(path: Path, file: RemoteFile) -> str:
    """The file's SHA-256, after comparing it with everything the publisher states."""
    if not path.is_file():
        raise AcquireError(f"{path} not found")
    size = path.stat().st_size
    if file.size is not None and size != file.size:
        raise AcquireError(f"{path} has {size:,} bytes, expected {file.size:,}")
    sha256, git = hashlib.sha256(), hashlib.sha1(f"blob {size}\0".encode())
    with open(path, "rb") as handle:
        while block := handle.read(1 << 22):
            sha256.update(block)
            if file.git_sha1:
                git.update(block)
    if file.sha256 and sha256.hexdigest() != file.sha256:
        raise AcquireError(f"{path} is damaged or another file (sha256 "
                           f"{sha256.hexdigest()[:12]}, expected {file.sha256[:12]})")
    if file.git_sha1 and git.hexdigest() != file.git_sha1:
        raise AcquireError(f"{path} is damaged or another file (Git id differs)")
    return sha256.hexdigest()


def need_space(folder: Path, size: int, spare: int = 2 * 1024**3) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(folder).free
    if free < size + spare:
        raise AcquireError(f"{folder} has {free / 1e9:.1f} GB free; "
                           f"{(size + spare) / 1e9:.1f} GB are needed")


def fetch_files(source: Source, folder: Path, say: Callable[[str], None]) -> dict[str, Any]:
    need_space(folder, sum(f.size or 0 for f in source.files
                           if not (folder / f.name).is_file()))
    got = {}
    for file in source.files:
        target = folder / file.name
        say(f"{'have ' if target.is_file() else 'fetch'} {file.name} ({(file.size or 0) / 1e6:,.1f} MB)")
        download(file.url, target)
        try:
            got[file.name] = check_file(target, file)
        except AcquireError:
            keep_old(target)                     # keep it for inspection, but out of the way
            raise
    return got


# --------------------------------------------------------------- one member of a remote zip
@dataclass(frozen=True)
class Member:
    name: str
    offset: int
    packed: int
    size: int
    crc: int
    method: int


def _read_range(url: str, start: int, end: int, attempts: int = 5) -> bytes:
    problem: Exception | str = ""
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(_request(url, start, end), timeout=60) as reply:
                if reply.status != 206:
                    raise AcquireError(f"{url} does not serve parts of the file")
                data = reply.read()
            if len(data) == end - start:
                return data
            problem = f"{len(data)} of {end - start} bytes"
        except (OSError, http.client.HTTPException) as exc:
            problem = exc
        time.sleep(attempt)
    raise AcquireError(f"{url}: bytes {start}-{end} could not be read ({problem})")


def zip_directory(url: str, size: int) -> tuple[int, int, int]:
    """Start, end and number of entries of a remote zip's table of contents."""
    base = max(0, size - 66_000)
    tail = _read_range(url, base, size)
    at = tail.rfind(b"PK\x05\x06")
    if at < 0:
        raise AcquireError(f"{url} is not a zip file")
    count, length, start = struct.unpack_from("<HII", tail, at + 10)
    if 0xFFFFFFFF in (length, start) or count == 0xFFFF:
        locator = tail.rfind(b"PK\x06\x07", 0, at)
        if locator < 0:
            raise AcquireError(f"{url}: its zip64 record is missing")
        where, = struct.unpack_from("<Q", tail, locator + 8)
        record = _read_range(url, where, where + 56)
        if record[:4] != b"PK\x06\x06":
            raise AcquireError(f"{url}: its zip64 record is damaged")
        count, length, start = struct.unpack_from("<QQQ", record, 32)
    return start, start + length, count


def scan_directory(path: Path, wanted: set[str]) -> dict[str, Member]:
    """Find members by base name in a saved table of contents, without loading it whole."""
    found: dict[str, Member] = {}
    with open(path, "rb", buffering=1 << 20) as handle:
        while (head := handle.read(46))[:4] == b"PK\x01\x02":
            method, = struct.unpack_from("<H", head, 10)
            crc, packed, size, n, extra_n, note_n = struct.unpack_from("<IIIHHH", head, 16)
            offset, = struct.unpack_from("<I", head, 42)
            name = handle.read(n).decode("utf-8", "replace")
            extra = handle.read(extra_n)
            handle.seek(note_n, 1)
            base = name.rsplit("/", 1)[-1]
            if base not in wanted:
                continue
            while len(extra) >= 4:
                tag, length = struct.unpack_from("<HH", extra)
                if tag == 1:
                    values = iter(struct.unpack_from(f"<{length // 8}Q", extra, 4))
                    size = next(values) if size == 0xFFFFFFFF else size
                    packed = next(values) if packed == 0xFFFFFFFF else packed
                    offset = next(values) if offset == 0xFFFFFFFF else offset
                extra = extra[4 + length:]
            found[base] = Member(name, offset, packed, size, crc, method)
    return found


def extract_member(url: str, member: Member) -> bytes:
    # The local header repeats the name and may carry its own extra field.
    head_room = 30 + len(member.name.encode()) + 256
    data = _read_range(url, member.offset, member.offset + head_room + member.packed)
    if data[:4] != b"PK\x03\x04":
        raise AcquireError(f"{member.name}: no zip entry at its place")
    n, extra_n = struct.unpack_from("<HH", data, 26)
    packed = data[30 + n + extra_n:][:member.packed]
    raw = packed if member.method == 0 else zlib.decompress(packed, -15)
    if len(raw) != member.size or zlib.crc32(raw) != member.crc:
        raise AcquireError(f"{member.name}: damaged (CRC differs)")
    return raw


# -------------------------------------------------------------------- PMC-OA
_STAIN = re.compile(
    r"\b(h\s?&\s?e|h\s?(?:and|/)\s?e stain\w*|ha?ematoxylin|histopatholog\w*|histolog\w*|"
    r"photomicrograph\w*|immunohistochem\w*)\b", re.I)
_NOT_A_SLIDE = re.compile(
    r"\b(x-?ray|radiograph\w*|ct|mri|tomograph\w*|ultraso\w*|endoscop\w*|western blot|"
    r"flow ?chart|graph|plot|bar chart|kaplan|fundus|survival curve\w*|dermoscop\w*|"
    r"electron microgra\w*|gel)\b", re.I)
_RULE = "caption names a histology stain or section and no other imaging method"


def is_histology(caption: str) -> bool:
    return bool(_STAIN.search(caption)) and not _NOT_A_SLIDE.search(caption) \
        and 6 <= len(caption.split()) <= 200


def pick_histology(rows: Iterable[Mapping[str, str]], limit: int, seed: int,
                   per_article: int = 2) -> list[dict[str, str]]:
    """Histology figures, a few per article, in an order fixed by the seed."""
    by_article: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if is_histology(row["caption"]):
            try:
                article, _ = pmc_ids(row["image"])
            except MultiDomainError:
                continue
            by_article[article].append({"image": row["image"], "caption": row["caption"],
                                        "article": article})

    def key(text: str) -> str:
        return hashlib.sha256(f"{seed}\x1f{text}".encode()).hexdigest()

    chosen = []
    for article in sorted(by_article, key=key):
        chosen += sorted(by_article[article], key=lambda r: key(r["image"]))[:per_article]
        if len(chosen) >= limit:
            break
    return chosen[:limit]


def article_licenses(articles: Sequence[str], batch: int = 40) -> dict[str, str]:
    """PMC number -> licence as Europe PMC states it. Articles without one are absent."""
    out: dict[str, str] = {}
    for i in range(0, len(articles), batch):
        some = articles[i:i + batch]
        query = urllib.parse.urlencode({
            "query": " OR ".join(f"PMCID:{a}" for a in some), "resultType": "core",
            "format": "json", "pageSize": 100})
        reply = _json(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{query}")
        for item in reply["resultList"]["result"]:
            if item.get("license") and item.get("pmcid") in some:
                out[item["pmcid"]] = str(item["license"]).upper()
    return out


def _json(url: str, attempts: int = 6) -> Any:
    problem: Exception | None = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(_request(url), timeout=60) as reply:
                return json.load(reply)
        except (OSError, ValueError, http.client.HTTPException) as exc:
            problem = exc
            time.sleep(2 * attempt)
    raise AcquireError(f"{url}: {problem}")


def fetch_pmc_oa(source: Source, folder: Path, limit: int, seed: int,
                 say: Callable[[str], None]) -> dict[str, Any]:
    listing, archive = source.files
    need_space(folder, source.download_bytes or 0)
    say(f"fetch {listing.name} ({(listing.size or 0) / 1e6:,.0f} MB)")
    captions = download(listing.url, folder / "download" / listing.name)
    check_file(captions, listing)

    def rows() -> Iterator[dict[str, str]]:
        with open(captions, encoding="utf-8") as handle:
            for line in handle:
                yield json.loads(line)

    # Some articles state no licence, so more are looked up than are needed.
    candidates = pick_histology(rows(), limit * 2, seed)
    say(f"looking up the licence of {len({c['article'] for c in candidates})} articles")
    licenses = article_licenses(sorted({c["article"] for c in candidates}))
    chosen = [c for c in candidates if c["article"] in licenses][:limit]

    start, end, count = zip_directory(archive.url, archive.size or 0)
    say(f"fetch the archive's table of contents ({(end - start) / 1e6:,.0f} MB, {count:,} files)")
    directory = download(archive.url, folder / "download" / "images.directory",
                         start=start, end=end)
    members = scan_directory(directory, {c["image"] for c in chosen})
    subset, absent = [], []
    for number, row in enumerate(chosen, 1):
        target = folder / "images" / row["image"]
        member = members.get(row["image"])
        if member is None:
            absent.append(row["image"])
            continue
        if not target.is_file() or target.stat().st_size != member.size:
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            part.write_bytes(extract_member(archive.url, member))
            part.replace(target)
        subset.append({
            "image": row["image"], "caption": row["caption"], "license": licenses[row["article"]],
            "license_source": f"Europe PMC, {CHECKED_ON[:4]} lookup", "selected_by": _RULE,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
        if number % 50 == 0:
            say(f"{number} of {len(chosen)} images")
    write_jsonl(folder / "subset.jsonl", subset)
    return {"images": len(subset), "absent_in_archive": absent, "without_licence":
            len({c["article"] for c in candidates}) - len(licenses)}


# ---------------------------------------------------------------------- ISIC
def fetch_isic(folder: Path, limit: int, seed: int, say: Callable[[str], None]
               ) -> dict[str, Any]:
    """HAM10000 images from the ISIC Archive: one per lesion, classes taken in turn."""
    need_space(folder, 200_000_000)
    listing = folder / "download" / "collection_212.jsonl"
    if not listing.is_file():
        url: str | None = ("https://api.isic-archive.com/api/v2/images/search/"
                           "?collections=212&limit=100")
        items: list[dict[str, Any]] = []
        while url:
            page = _json(url)
            items += page["results"]
            url = page.get("next")
            say(f"{len(items):,} of {page.get('count')} entries")
        write_jsonl(listing, items)
    items = read_jsonl(listing)
    by_class: dict[str, dict[str, dict]] = defaultdict(dict)
    for item in items:
        clinical = item["metadata"].get("clinical", {})
        label, lesion = isic_diagnosis(clinical), clinical.get("lesion_id")
        if label and lesion and item["copyright_license"].upper().startswith("CC"):
            by_class[label].setdefault(lesion, item)
    chosen = in_turn(by_class, limit, seed)
    for number, item in enumerate(chosen, 1):
        file = item["files"]["full"]
        target = download(file["url"], folder / "images" / f"{item['isic_id']}.jpg")
        check_file(target, RemoteFile(target.name, file["url"], file["size"]))
        if number % 50 == 0:
            say(f"{number} of {len(chosen)} images")
    write_jsonl(folder / "isic_metadata.jsonl", chosen)
    return {"images": len(chosen), "classes": {k: len(v) for k, v in sorted(by_class.items())}}


def in_turn(by_class: Mapping[str, Mapping[str, Any]], limit: int, seed: int) -> list[Any]:
    """Take one item of each class after the other until ``limit`` is reached."""
    def key(text: str) -> str:
        return hashlib.sha256(f"{seed}\x1f{text}".encode()).hexdigest()

    queues = [[group[name] for name in sorted(group, key=key)]
              for _, group in sorted(by_class.items())]
    chosen: list[Any] = []
    while len(chosen) < limit and any(queues):
        for queue in queues:
            if queue and len(chosen) < limit:
                chosen.append(queue.pop(0))
    return chosen


# ----------------------------------------------------------------------- Git
def _git(folder: Path, *args: str, text: str | None = None) -> str:
    try:
        done = subprocess.run(["git", "-C", str(folder), *args], input=text, text=True,
                              encoding="utf-8", capture_output=True)
    except OSError as exc:
        raise AcquireError(f"git cannot be started: {exc}") from None
    if done.returncode:
        raise AcquireError(f"git {args[0]} failed: {done.stderr.strip()[-400:]}")
    return done.stdout


def fetch_git(source: Source, folder: Path, limit: int, seed: int,
              say: Callable[[str], None]) -> dict[str, Any]:
    """Only the needed files of one commit, by a partial clone. Git checks their content."""
    need_space(folder, 600_000_000)
    if not (folder / ".git").is_dir():
        _git(folder, "init", "-q")
        _git(folder, "remote", "add", "origin", source.repository or "")
    _git(folder, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", source.commit or "")

    def checkout(patterns: Sequence[str]) -> None:
        _git(folder, "sparse-checkout", "set", "--no-cone", "--stdin",
             text="\n".join(patterns) + "\n")
        _git(folder, "checkout", "-q", "--detach", source.commit or "")

    if source.id == "covid-cxr-substitute":
        checkout(["/metadata.csv"])
        names = [r["filename"] for r in _csv(folder / "metadata.csv") if usable_covid(r)]
        patterns = ["/metadata.csv", *(f"/images/{_escape(n)}" for n in names)]
    elif source.id == "ham10000-mirror":
        checkout(["/HAM10000_metadata.csv"])
        classes: dict[str, dict[str, dict]] = defaultdict(dict)
        for row in _csv(folder / "HAM10000_metadata.csv"):
            classes[row["dx"]].setdefault(row["lesion_id"], row)
        patterns = ["/HAM10000_metadata.csv", *(
            f"/images/{r['dx']}/{r['image_id']}.jpg" for r in in_turn(classes, limit, seed))]
    elif source.id == "hei-med-substitute":
        patterns = ["/README.md", "/DMED/*.jpg", "/DMED/*.GND"]
    else:
        patterns = ["/data/pubmed_fulltexts/*/extracted_subfigures/selected_he/*",
                    "/data/pubmed_fulltexts/**/*.nxml"]
    say(f"fetch {len(patterns)} pattern(s) of {source.repository}")
    checkout(patterns)
    files = [p for p in folder.rglob("*") if p.is_file() and ".git" not in p.parts]
    return {"files": len(files), "bytes": sum(p.stat().st_size for p in files),
            "types": dict(Counter(p.suffix.lower() for p in files))}


def _escape(name: str) -> str:
    return re.sub(r"([\\*?\[\]!# ])", r"\\\1", name)


def acquire(source_id: str, folder: Path, *, limit: int = 500, seed: int = 20261223,
            say: Callable[[str], None] = print) -> dict[str, Any]:
    """Get one source into ``folder`` and leave a receipt there."""
    if source_id not in SOURCES:
        raise AcquireError(f"unknown source {source_id!r}; known: {', '.join(SOURCES)}")
    source, folder = SOURCES[source_id], Path(folder)
    if source.method in ("existing", "iu-ingest"):
        raise AcquireError(f"{source.title} is not downloaded here. " + " | ".join(
            [source.status, *source.notes]))
    folder.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if source.method == "files":
        result: dict[str, Any] = {"sha256": fetch_files(source, folder, say)}
    elif source.method == "pmc-oa":
        result = fetch_pmc_oa(source, folder, limit, seed, say)
    elif source.method == "isic":
        result = fetch_isic(folder, limit, seed, say)
    else:
        result = fetch_git(source, folder, limit, seed, say)
    receipt = {
        "schema": "mmed.receipt/1", "source": source.id, "license": source.license,
        "homepage": source.homepage, "commit": source.commit, "limit": limit, "seed": seed,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": round(time.time() - started, 1), "result": result}
    write_json(folder / "acquisition_receipt.json", receipt)
    return receipt


def verify_files(source_id: str, folder: Path) -> dict[str, str]:
    """Check files that were obtained some other way against the manifest."""
    return {f.name: check_file(Path(folder) / f.name, f) for f in SOURCES[source_id].files}


__all__ = ["SOURCES", "AcquireError", "acquire", "manifest", "read_json", "verify_files"]
