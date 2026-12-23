"""Preference pairs as the paper builds them (section 3.3, Algorithm 1).

Four answers are needed per training image: with and without the retrieved records, for the
image itself and for an unrelated, noised image. A pair is kept only where the answers show
the behaviour that it is meant to correct:

* ``cross_modality``: the model is right with the image and the records, wrong on the noised
  image alone, and right on the noised image once it sees the records. It copied them.
* ``overall_uses_evidence``: right with the records, wrong without.
* ``overall_resists_evidence``: right without the records, wrong with them.

The first condition follows the paper's prose; line 7 of its Algorithm 1 is written slightly
differently. Our addition: the unrelated image must also carry another diagnosis.

Only this data is prepared. Training Qwen3-VL-4B on it does not fit a 4 GB card and is not
done. "Right" needs a recorded label, so reports and captions give no pairs.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Mapping, Sequence

from m1.multidomain.evaluate import is_correct
from m1.multidomain.schema import MultiDomainError

SCHEMA = "mmed.preference/1"
#: Of 1000 diffusion steps. The paper leaves its value open.
NOISE_STEP = 500
KINDS = ("cross_modality", "overall_uses_evidence", "overall_resists_evidence")


def least_similar(vector: Any, vectors: Any, allowed: Sequence[int]) -> int:
    """The row whose image is least like the query's: the paper's unrelated image."""
    import numpy

    if not len(allowed):
        raise MultiDomainError("there is no other image to use as the unrelated one")
    scores = numpy.asarray(vectors)[list(allowed)] @ numpy.asarray(vector)
    return int(allowed[int(scores.argmin())])


def pairs_from(answers: Mapping[str, Mapping[str, Any]], task: Mapping[str, Any]
               ) -> list[dict[str, Any]]:
    """The preference pairs that four answers support, possibly none.

    ``answers`` has ``image_rag``, ``image_only``, ``noised_rag`` and ``noised_only``.
    """
    right = {name: is_correct(a["answer"], task) for name, a in answers.items()}
    if None in right.values():
        return []

    def pair(kind: str, chosen: str, rejected: str) -> dict[str, Any]:
        return {
            "kind": kind, "question": task["question"], "reference": task["reference"],
            "chosen": answers[chosen]["raw"], "chosen_from": chosen,
            "chosen_prompt": answers[chosen]["prompt"],
            "rejected": answers[rejected]["raw"], "rejected_from": rejected,
            "rejected_prompt": answers[rejected]["prompt"]}

    out = []
    if right["image_rag"] and not right["noised_only"] and right["noised_rag"]:
        out.append(pair(KINDS[0], "image_rag", "noised_rag"))
    if right["image_rag"] and not right["image_only"]:
        out.append(pair(KINDS[1], "image_rag", "image_only"))
    if right["image_only"] and not right["image_rag"]:
        out.append(pair(KINDS[2], "image_only", "image_rag"))
    return out


def collect(cases: Sequence[Mapping[str, Any]],
            ask: Callable[[Mapping[str, Any], bool, bool], Mapping[str, Any]]
            ) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Ask the four questions for every case. ``ask(case, noised, with_records)``."""
    pairs: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    for case in cases:
        if case["split"] != "train":
            raise MultiDomainError(f"{case['record_id']} is a {case['split']} record; "
                                   "preference data comes from training records only")
    for case in cases:
        answers = {"image_rag": ask(case, False, True), "image_only": ask(case, False, False),
                   "noised_rag": ask(case, True, True), "noised_only": ask(case, True, False)}
        found = pairs_from(answers, case["task"])
        stats["cases"] += 1
        stats["cases_without_a_pair"] += not found
        for p in found:
            stats[p["kind"]] += 1
            pairs.append({
                "schema": SCHEMA, "record_id": case["record_id"], "domain": case["domain"],
                "image_path": case["image_path"], "unrelated_image_path": case["unrelated"],
                "noise_step": NOISE_STEP, "noise_seed": case["noise_seed"],
                "retrieved": case["retrieved"], **p})
    return pairs, dict(stats)
