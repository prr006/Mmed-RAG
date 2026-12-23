"""Retrieval scores, answer scores and the encoder comparison.

What is scored depends on what a dataset can support. A recorded label allows a question
with a checkable answer. A report, note or caption allows a comparison of words, which is
not a judgement of correctness, and no accuracy is ever computed from it. A generated
description is not used as a reference at all.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

from m1.eval import metrics
from m1.eval.ndcg import ndcg_at_k
from m1.multidomain.index import DomainIndex
from m1.multidomain.retrieve import DIRECTIONS, QueryIdentity, rows_to_skip
from m1.multidomain.schema import REFERENCE_TEXT_TYPES, UnifiedRecord, embedding_text

KS = (1, 3, 5)
#: The search the retriever uses, so the encoder is chosen by it.
PRIMARY = "image_to_text"


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


# ---------------------------------------------------------------- encoder comparison
def paired_retrieval(records: Sequence[UnifiedRecord], images: Any, texts: Any) -> dict[str, Any]:
    """Within one split: does an image find its own text, and a text its own image?

    Texts that are word for word the same (a class label, the panels of a figure) are one
    entry, so a copy cannot count as a miss. Other ties count against the encoder.
    """
    import numpy

    keys = [embedding_text(r) for r in records]
    distinct = list(dict.fromkeys(keys))
    own = [distinct.index(k) for k in keys]
    scores = numpy.asarray(images) @ numpy.asarray(texts)[[keys.index(k) for k in distinct]].T

    def summary(ranks: list[int], candidates: int, chance: list[float]) -> dict[str, Any]:
        return {
            "candidates": candidates, "mrr": metrics.mean_reciprocal_rank(ranks),
            **{f"recall@{k}": metrics.recall_at_k_mean(ranks, k) for k in KS},
            "chance_recall@1": mean(chance), "reciprocal_ranks": [1 / r for r in ranks]}

    backwards = []
    for i in range(len(distinct)):
        mine = [j for j, o in enumerate(own) if o == i]
        others = numpy.delete(scores[:, i], mine)
        backwards.append(int((others >= scores[mine, i].max()).sum()) + 1)
    return {
        "queries": len(records), "distinct_texts": len(distinct),
        "image_to_text": summary(
            [int((row >= row[o]).sum()) for row, o in zip(scores, own)], len(distinct),
            [1 / len(distinct)] * len(records)),
        "text_to_image": summary(
            backwards, len(records), [own.count(i) / len(own) for i in range(len(distinct))])}


def compare_encoders(results: Mapping[str, Mapping[str, Any]], *, seed: int = 20261223,
                     samples: int = 2000) -> dict[str, Any]:
    """Rank the measured encoders by their mean image-to-text MRR over the domains.

    The gap between the best two gets a 95% bootstrap interval over the same queries. An
    encoder that failed to run stays in the table with its reason and cannot be chosen.
    """
    import numpy

    ran = {n: r for n, r in results.items() if r.get("status") == "measured"}
    out: dict[str, Any] = {
        "chosen": None, "not_measured": {n: r.get("reason") for n, r in results.items()
                                         if n not in ran}}
    if not ran:
        return {**out, "reason": "no encoder could be measured", "scores": {}}
    if len({(r["split"], r["records_digest"]) for r in ran.values()}) > 1:
        raise ValueError("the encoders were measured on different records; benchmark them again")
    table = {n: {d: v[PRIMARY]["mrr"] for d, v in r["retrieval"].items()} for n, r in ran.items()}
    domains = sorted(next(iter(table.values())))
    score = {n: mean([t[d] for d in domains]) or 0.0 for n, t in table.items()}
    order = sorted(score, key=lambda n: (-score[n], n))
    out |= {"chosen": order[0], "measure": f"mean {PRIMARY} MRR over {', '.join(domains)}",
            "scores": {n: score[n] for n in order}, "by_domain": table}
    if len(order) == 1:
        return {**out, "reason": "the only encoder that was measured; nothing was compared"}
    rng, (first, second) = numpy.random.default_rng(seed), order[:2]
    gaps = numpy.zeros(samples)
    for d in domains:
        delta = numpy.subtract(*(ran[n]["retrieval"][d][PRIMARY]["reciprocal_ranks"]
                                 for n in (first, second)))
        gaps += delta[rng.integers(0, len(delta), (samples, len(delta)))].mean(1) / len(domains)
    low, high = (float(x) for x in numpy.percentile(gaps, [2.5, 97.5]))
    return {**out, "gap_to_second": {"second": second, "gap": score[first] - score[second],
                                     "ci95": [low, high]},
            "reason": (f"highest score; the interval of the gap to {second} is above zero"
                       if low > 0 else
                       f"highest score, but the difference to {second} may be chance")}


# ------------------------------------------------------------------ corpus retrieval
def corpus_retrieval(
    index: DomainIndex, records: Sequence[UnifiedRecord], groups: Mapping[str, str],
    images: Any, texts: Any, *, by: str = "diagnosis",
) -> dict[str, Any]:
    """Held-out queries against the training corpus; relevant means the same ``by`` field.

    A diagnosis is the only relevance the datasets record. For records without one the
    result says so instead of giving a number. ``by="domain"`` measures an index over all
    domains: does it stay in the query's domain?
    """
    queries = [(i, r) for i, r in enumerate(records) if getattr(r, by)]
    out: dict[str, Any] = {"queries": len(queries), "corpus": len(index.rows),
                           "relevance": f"same recorded {by}"}
    if not queries:
        return {**out, "not_measured": f"these records have no {by} to judge relevance by"}
    skips = [set(rows_to_skip(index, QueryIdentity(
        r.record_id, groups[r.record_id], r.image_checksum, r.original_text)))
        for _, r in queries]
    for direction, (kind, side) in DIRECTIONS.items():
        if kind == "text" and by == "diagnosis" and all(
                r.text_type == "diagnostic_label" for _, r in queries):
            out[direction] = {"not_measured": "the query text would be the answer itself"}
            continue
        found: dict[str, list[float]] = defaultdict(list)
        for (i, record), skip in zip(queries, skips):
            relevant = {j for j, row in enumerate(index.rows)
                        if j not in skip and row[by] == getattr(record, by)}
            if not relevant:
                found["without_relevant_record"].append(1)
                continue
            ids = [row for row, _ in index.search((images if kind == "image" else texts)[i],
                                                  side, max(KS), leave_out=skip)]
            rank = next((n for n, j in enumerate(ids, 1) if j in relevant), None)
            found[f"mrr@{max(KS)}"].append(metrics.reciprocal_rank(rank))
            found["chance_precision"].append(len(relevant) / (len(index.rows) - len(skip)))
            for k in KS:
                hits = sum(j in relevant for j in ids[:k])
                found[f"precision@{k}"].append(hits / k)
                found[f"hit_rate@{k}"].append(metrics.recall_at_k(rank, k))
                found[f"recall@{k}"].append(hits / len(relevant))
                found[f"ndcg@{k}"].append(ndcg_at_k(ids, relevant, k) or 0.0)
        out[direction] = {k: (len(v) if k == "without_relevant_record" else mean(v))
                          for k, v in found.items()}
    return out


# ----------------------------------------------------------------------- questions
def question_for(record: UnifiedRecord, diagnoses: Sequence[str]) -> dict[str, Any]:
    """The question a record can answer, with its reference. Labels become options."""
    if record.text_type == "diagnostic_label" and record.diagnosis:
        options = sorted(set(diagnoses) | {record.diagnosis})
        positive = [o for o in options if not o.startswith("no ")]
        if len(options) == 2 and len(positive) == 1:
            finding = positive[0].removesuffix(" marked")
            return {"kind": "yes_no", "options": ["yes", "no"],
                    "reference": "yes" if record.diagnosis == positive[0] else "no",
                    "question": f"Does this image show {finding}? Answer yes or no."}
        return {"kind": "choice", "reference": record.diagnosis, "options": options,
                "question": "Which one of these diagnoses fits the image best: "
                            + "; ".join(options) + "?"}
    if record.text_type in REFERENCE_TEXT_TYPES:
        return {"kind": "description", "reference": record.original_text, "options": None,
                "question": "What does this image show? Describe the relevant findings."}
    return {"kind": "no_reference", "reference": None, "options": None,
            "question": "What does this image show?"}


def _words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def chosen_option(answer: str, options: Sequence[str]) -> str | None:
    """The one option an answer names, or ``None`` if it names none or several."""
    text = f" {_words(answer)} "
    named = [o for o in options if f" {_words(o)} " in text]
    # An option whose name is part of a longer named option is not a second choice.
    named = [o for o in named
             if not any(o != p and f" {_words(o)} " in f" {_words(p)} " for p in named)]
    return named[0] if len(named) == 1 else None


def is_correct(answer: str, task: Mapping[str, Any]) -> bool | None:
    """Whether a checkable answer is right; ``None`` where the task has no such answer."""
    if task["kind"] == "yes_no":
        first = re.match(r"\W*(yes|no)\b", answer, re.I)
        return bool(first) and first[1].lower() == task["reference"]
    if task["kind"] == "choice":
        return chosen_option(answer, task["options"]) == task["reference"]
    return None


# ------------------------------------------------------------------- answer scores
def token_f1(answer: str, reference: str) -> float:
    a, b = Counter(_words(answer).split()), Counter(_words(reference).split())
    same = sum((a & b).values())
    return 2 * same / (sum(a.values()) + sum(b.values())) if same else 0.0


def rouge_l(answer: str, reference: str) -> float:
    """F1 of the longest common subsequence of words."""
    a, b = _words(answer).split(), _words(reference).split()
    row = [0] * (len(b) + 1)
    for x in a:
        previous = 0
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], previous + 1 if x == y else max(row[j], row[j - 1])
    return 2 * row[-1] / (len(a) + len(b)) if row[-1] else 0.0


#: Findings whose unsupported mention would matter. A small, fixed list on purpose.
FINDINGS = frozenset("""
adenocarcinoma aneurysm atelectasis atrophy calcification carcinoma cardiomegaly
consolidation cyst cupping drusen edema effusion emphysema exudate fibrosis fracture
glaucoma granuloma hemorrhage hernia hyperplasia inflammation keratosis lymphoma melanoma
metastasis microaneurysm mitosis necrosis neovascularization nevus nodule opacity
pigmentation pneumonia pneumothorax retinopathy sarcoma scarring tuberculosis ulceration
""".split())
_VARIANTS = {
    "oedema": "edema", "haemorrhage": "hemorrhage", "haemorrhages": "hemorrhage",
    "naevus": "nevus", "nevi": "nevus", "naevi": "nevus", "metastases": "metastasis",
    "opacities": "opacity", "mitoses": "mitosis", "keratoses": "keratosis"}
_DENIED = re.compile(r"\b(no|without|absence of|not|rather than|excludes?|negative for)\b", re.I)


def findings(text: str) -> set[str]:
    """Findings a text asserts. One that is denied earlier in the same clause is left out."""
    out = set()
    for clause in re.split(r"[.;:\n]|\bbut\b", text.lower()):
        denied = _DENIED.search(clause)
        for word in re.finditer(r"[a-z]+", clause):
            name = _VARIANTS.get(word[0], word[0])
            name = name if name in FINDINGS else name.removesuffix("s")
            if name in FINDINGS and not (denied and denied.start() < word.start()):
                out.add(name)
    return out


def unsupported(answer: str, reference: str, evidence: Sequence[str]) -> dict[str, Any]:
    """Findings asserted in an answer that neither the reference nor the evidence mentions.

    A rough count by words from a fixed list: it misses paraphrases, and a finding that is
    truly visible but unmentioned counts against the answer.
    """
    said, backed = findings(answer), findings(reference)
    in_evidence = {f for e in evidence for f in findings(e)}
    return {"asserted": sorted(said), "not_in_reference": sorted(said - backed),
            "unsupported": sorted(said - backed - in_evidence)}


def score_answer(result: Mapping[str, Any], task: Mapping[str, Any]) -> dict[str, Any]:
    """Every score that this task's reference allows, and nothing else."""
    out: dict[str, Any] = {"kind": task["kind"], "correct": is_correct(result["answer"], task),
                           "invented_citations": len(result["invented_citations"])}
    if task["kind"] == "description":
        said = " ".join(filter(None, (result["answer"], result["image"])))
        out |= {"token_f1": token_f1(said, task["reference"]),
                "rouge_l": rouge_l(said, task["reference"]),
                **unsupported(said, task["reference"], [r["text"] for r in result["records"]])}
    return out


def summarise(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Both conditions side by side, over the cases that both of them answered."""
    paired = [c for c in cases if {"rag", "no_rag"} <= set(c["scores"])]
    out: dict[str, Any] = {"cases": len(cases), "answered_both_ways": len(paired),
                           "failed": len(cases) - len(paired)}
    for condition in ("no_rag", "rag"):
        scores = [c["scores"][condition] for c in paired]
        checkable = [float(s["correct"]) for s in scores if s["correct"] is not None]
        written = [s for s in scores if s["kind"] == "description"]
        said = sum(len(s["asserted"]) for s in written)

        def rate(key: str) -> float | None:
            return sum(len(s[key]) for s in written) / said if said else None

        out[condition] = {
            "checkable_answers": len(checkable), "accuracy": mean(checkable),
            "descriptions": len(written), "token_f1": mean([s["token_f1"] for s in written]),
            "rouge_l": mean([s["rouge_l"] for s in written]), "asserted_findings": said,
            # The first rate treats both conditions alike; the second credits the records.
            "findings_not_in_reference": rate("not_in_reference"),
            "findings_unsupported": rate("unsupported"),
            "invented_citations": sum(s["invented_citations"] for s in scores),
            "mean_seconds": mean([c["answers"][condition]["seconds"] for c in paired])}
    both = [(c["scores"]["no_rag"]["correct"], c["scores"]["rag"]["correct"]) for c in paired]
    fixed, broken = both.count((False, True)), both.count((True, False))
    out["changed_by_rag"] = {"corrected": fixed, "made_wrong": broken,
                             "exact_p": metrics.binomial_two_sided_p(fixed, broken)
                             if fixed + broken else None}
    return out
