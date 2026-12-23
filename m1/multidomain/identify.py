"""Which domain an image belongs to, and when not to guess.

The paper fine-tunes BiomedCLIP on a small set of images with domain labels. Here the shared
encoder stays frozen and only a linear layer on its image vectors is trained, which takes
seconds on a CPU. The training images are the retrieval corpus's own; held-out images only
measure it.

The four domains come from different datasets, so the layer can lean on how a dataset looks
as well as on what the image shows. Images from another source may do worse than the score
measured here, and an image from none of the four domains should be refused.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from m1.multidomain.encoders import require_same_encoder
from m1.multidomain.schema import MultiDomainError, read_json, write_json
from m1.routing import (
    DomainPrediction, DomainRegistry, RetrieverBinding, evaluate_domain_classifier,
)

SCHEMA = "mmed.domain-head/1"
#: Below this share the image is not routed; the user chooses. Not a calibrated probability.
MIN_SHARE = 0.6
#: An image further from its domain's average than nearly all training images is not routed.
_FLOOR_PERCENTILE = 1.0


@dataclass(frozen=True)
class DomainDecision:
    domain: str | None
    shares: Mapping[str, float]
    reason: str


def _softmax(values: Any) -> Any:
    import numpy

    shifted = numpy.exp(values - values.max(1, keepdims=True))
    return shifted / shifted.sum(1, keepdims=True)


def train(vectors: Any, domains: Sequence[str], encoder: Mapping[str, Any], *,
          l2: float = 1e-3, steps: int = 3000) -> dict[str, Any]:
    """Multinomial logistic regression with every domain counting the same."""
    import numpy

    names = sorted(set(domains))
    if len(names) < 2:
        raise MultiDomainError("domain identification needs at least two domains")
    rows = numpy.asarray(vectors, numpy.float64)
    target = numpy.array([names.index(d) for d in domains])
    counts = numpy.bincount(target)
    share = (1 / counts / len(names))[target][:, None]
    wanted = numpy.eye(len(names))[target]
    x = numpy.hstack([rows, numpy.ones((len(rows), 1))])
    weights = numpy.zeros((x.shape[1], len(names)))
    ahead, momentum = weights, 1.0
    rate = 1 / (0.5 * numpy.linalg.eigvalsh((x * share).T @ x)[-1] + l2)
    for _ in range(steps):                                  # Nesterov's accelerated descent
        gradient = x.T @ (share * (_softmax(x @ ahead) - wanted)) + l2 * ahead
        new = ahead - rate * gradient
        later = (1 + (1 + 4 * momentum**2) ** 0.5) / 2
        ahead = new + (momentum - 1) / later * (new - weights)
        weights, momentum = new, later
    centres, floors = {}, {}
    for i, name in enumerate(names):
        own = rows[target == i]
        centre = own.mean(0) / numpy.linalg.norm(own.mean(0))
        centres[name] = centre.tolist()
        floors[name] = float(numpy.percentile(own @ centre, _FLOOR_PERCENTILE))
    return {"schema": SCHEMA, "encoder": dict(encoder), "domains": names, "l2": l2,
            "steps": steps, "weights": weights.tolist(), "centres": centres, "floors": floors,
            "min_share": MIN_SHARE, "trained_on": dict(zip(names, counts.tolist()))}


def decide(head: Mapping[str, Any], vector: Any) -> DomainDecision:
    """The domain of one image vector, or ``None`` with the reason."""
    import numpy

    row = numpy.asarray(vector, numpy.float64).reshape(-1)
    weights = numpy.asarray(head["weights"])
    if len(row) + 1 != len(weights):
        raise MultiDomainError("the domain head belongs to another encoder")
    values = _softmax(numpy.append(row, 1.0)[None] @ weights)[0]
    shares = {d: float(v) for d, v in zip(head["domains"], values)}
    best = max(shares, key=lambda d: (shares[d], d))
    closeness = float(row @ numpy.asarray(head["centres"][best]))
    if shares[best] < head["min_share"]:
        return DomainDecision(None, shares, f"no domain reaches a share of {head['min_share']}")
    if closeness < head["floors"][best]:
        return DomainDecision(
            None, shares, f"closest to {best}, but less alike than 99% of the {best} images "
            f"in the corpus ({closeness:.3f}, needed {head['floors'][best]:.3f})")
    return DomainDecision(best, shares, "linear layer on the shared encoder's image vector")


def evaluate(head: Mapping[str, Any], vectors: Any, domains: Sequence[str]) -> dict[str, Any]:
    """Accuracy, AUROC and confusion from the project's evaluator, plus the refusals."""
    registry = DomainRegistry(tuple(
        RetrieverBinding(d, "0" * 64, head["encoder"]["encoder_id"]) for d in head["domains"]))
    decisions = [decide(head, v) for v in vectors]
    result = evaluate_domain_classifier(
        [DomainPrediction(i, {k: min(1.0, v) for k, v in d.shares.items()},
                          max(d.shares, key=lambda n: (d.shares[n], n)))
         for i, d in enumerate(decisions)],
        dict(enumerate(domains)), registry)
    routed = [(d.domain, gold) for d, gold in zip(decisions, domains) if d.domain]
    return {**result, "routed": len(routed), "refused": len(decisions) - len(routed),
            "routed_correctly": sum(a == b for a, b in routed)}


def save(path: Path, head: Mapping[str, Any]) -> None:
    write_json(path, head)


def load(path: Path, encoder: Mapping[str, Any]) -> dict[str, Any]:
    head = read_json(path)
    require_same_encoder(encoder, head["encoder"])
    return head
