"""Domain classification and routing (paper Sec. 3.1) — structure, not weights.

The paper's domain-ID stage is a fine-tuned BiomedCLIP classifier whose scores
select a per-domain retriever. Those weights were never released (issues #41 /
#46), so this module implements everything that does not require them and
refuses — by name — everything that does:

* :class:`DomainRegistry` / :class:`DomainRouter` bind each known domain to its
  corpus + retriever binding and refuse unknown domains (no silent fallback to
  a default retriever — routing the ophthalmology query through a radiology
  retriever would be a methodology substitution, not a convenience).
* :class:`DomainPrediction` + :func:`evaluate_domain_classifier` score a
  classifier's *outputs* (supplied by the operator when weights exist):
  accuracy, per-class one-vs-rest AUROC (``m1.eval.metrics.auroc``), and the
  confusion matrix — with the same one-class refusal the metric already has.
* the per-domain retrieval view reuses the P1 endpoint code, so pooled primary
  (D18) and per-domain diagnostics come from one implementation.

This experiment is ophthalmology-first on a single-domain corpus; the registry
still models multiple domains because collapsing the structure would make the
router untestable and the multi-domain claim unauditable.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Mapping, Sequence

from m1.data.schema import M1Error
from m1.eval import metrics as metric_mod
from m1.eval import retrieval_metrics as retrieval_mod
from m1.eval.retrieval import Pair


class DomainError(M1Error):
    """A routing decision, registry, or classifier evaluation is invalid."""


@dataclass(frozen=True, slots=True)
class RetrieverBinding:
    """One domain's retrieval half: which corpus, which retriever, which digest."""

    domain_id: str
    corpus_artifact_sha256: str
    retriever_id: str
    checkpoint_sha256: str = ""      # empty = frozen embedding baseline (S4)

    def to_dict(self) -> dict:
        return {
            "domain_id": self.domain_id,
            "corpus_artifact_sha256": self.corpus_artifact_sha256,
            "retriever_id": self.retriever_id,
            "checkpoint_sha256": self.checkpoint_sha256,
        }


@dataclass(frozen=True, slots=True)
class DomainRegistry:
    """Known domains. Construction validates; lookup never guesses."""

    bindings: tuple[RetrieverBinding, ...]
    default_domain: str | None = None   # opt-in only; None = refuse unknown

    def __post_init__(self) -> None:
        if not self.bindings:
            raise DomainError("registry has no domains — refusing to route anywhere")
        seen: set[str] = set()
        for binding in self.bindings:
            if not binding.domain_id:
                raise DomainError("binding with empty domain_id")
            if binding.domain_id in seen:
                raise DomainError(f"duplicate domain {binding.domain_id!r}")
            seen.add(binding.domain_id)
        if self.default_domain is not None and self.default_domain not in seen:
            raise DomainError(
                f"default_domain {self.default_domain!r} is not a registered domain"
            )

    @property
    def domain_ids(self) -> tuple[str, ...]:
        return tuple(b.domain_id for b in self.bindings)

    def binding(self, domain_id: str) -> RetrieverBinding:
        for binding in self.bindings:
            if binding.domain_id == domain_id:
                return binding
        if self.default_domain is not None:
            for binding in self.bindings:
                if binding.domain_id == self.default_domain:
                    return binding
        raise DomainError(
            f"unknown domain {domain_id!r}; registered: {list(self.domain_ids)} — "
            "no silent fallback (a wrong-domain retriever is a methodology change)"
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "DomainRegistry":
        raw_domains = payload.get("domains")
        if not isinstance(raw_domains, Sequence) or isinstance(raw_domains, (str, bytes)):
            raise DomainError('registry needs a "domains" list')
        bindings = []
        for item in raw_domains:
            if not isinstance(item, Mapping):
                raise DomainError(f"domain entry must be an object, got {type(item).__name__}")
            try:
                bindings.append(
                    RetrieverBinding(
                        domain_id=str(item["domain_id"]),
                        corpus_artifact_sha256=str(item["corpus_artifact_sha256"]),
                        retriever_id=str(item["retriever_id"]),
                        checkpoint_sha256=str(item.get("checkpoint_sha256", "")),
                    )
                )
            except KeyError as exc:
                raise DomainError(f"domain entry missing {exc}") from None
        default = payload.get("default_domain")
        return cls(
            bindings=tuple(bindings),
            default_domain=None if default is None else str(default),
        )

    def to_dict(self) -> dict:
        return {
            "domains": [b.to_dict() for b in self.bindings],
            "default_domain": self.default_domain,
        }


@dataclass(frozen=True, slots=True)
class DomainRouter:
    """Routes domain → binding. Deterministic; refuses rather than defaults."""

    registry: DomainRegistry

    def route(self, domain_id: str) -> RetrieverBinding:
        if not isinstance(domain_id, str) or not domain_id:
            raise DomainError(f"domain_id must be a non-empty string, got {domain_id!r}")
        return self.registry.binding(domain_id)

    def route_batch(self, domain_ids: Sequence[str]) -> tuple[RetrieverBinding, ...]:
        if not domain_ids:
            raise DomainError("empty routing batch — refusing (nothing to retrieve for)")
        return tuple(self.route(d) for d in domain_ids)


# --------------------------------------------------------------------------- #
# classifier evaluation (operator-supplied predictions; weights never here)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class DomainPrediction:
    """One item's classifier output: scores per domain + the argmax."""

    item_id: int
    scores: Mapping[str, float]
    predicted: str

    def validate(self, registry: DomainRegistry) -> None:
        if not self.scores:
            raise DomainError(f"item {self.item_id}: empty score vector")
        known = set(registry.domain_ids)
        unknown = sorted(set(self.scores) - known)
        if unknown:
            raise DomainError(
                f"item {self.item_id}: scores for unregistered domain(s) {unknown}"
            )
        if self.predicted not in known:
            raise DomainError(
                f"item {self.predicted!r} predicted but not registered "
                f"(registered: {sorted(known)})"
            )
        best = max(self.scores, key=lambda d: (self.scores[d], d))
        if best != self.predicted:
            raise DomainError(
                f"item {self.item_id}: predicted {self.predicted!r} but argmax is "
                f"{best!r} — predictions must be reproducible from scores"
            )
        for domain_id, value in self.scores.items():
            if not isinstance(value, (int, float)) or not (0.0 <= float(value) <= 1.0):
                raise DomainError(
                    f"item {self.item_id}: score for {domain_id!r} outside [0, 1]: {value!r}"
                )


def evaluate_domain_classifier(
    predictions: Sequence[DomainPrediction],
    gold: Mapping[int, str],
    registry: DomainRegistry,
) -> dict:
    """Accuracy + one-vs-rest AUROC per domain + confusion (paper A.7 shape).

    Refuses rather than scores when an item is missing, when a class has no
    positives (``metrics.auroc``'s one-class rule), or when gold contains an
    unregistered domain.
    """
    if not predictions:
        raise DomainError("no predictions to evaluate")
    seen: set[int] = set()
    for prediction in predictions:
        if prediction.item_id in seen:
            raise DomainError(f"duplicate prediction for item {prediction.item_id}")
        seen.add(prediction.item_id)
        prediction.validate(registry)
    missing = sorted(set(gold) - seen)
    extra = sorted(seen - set(gold))
    if missing or extra:
        raise DomainError(
            f"prediction/gold coverage differs: missing {missing[:5]}, extra {extra[:5]}"
        )
    for item_id, domain_id in gold.items():
        if domain_id not in registry.domain_ids:
            raise DomainError(
                f"gold domain {domain_id!r} (item {item_id}) is not registered"
            )

    correct = sum(
        1 for p in predictions if p.predicted == gold[p.item_id]
    )
    domains = list(registry.domain_ids)
    confusion = {
        d: {e: 0 for e in domains} for d in domains
    }
    for p in predictions:
        confusion[gold[p.item_id]][p.predicted] += 1

    aurocs: dict[str, float] = {}
    for domain_id in domains:
        labels = [1 if gold[p.item_id] == domain_id else 0 for p in predictions]
        scores = [float(p.scores[domain_id]) for p in predictions]
        try:
            aurocs[domain_id] = float(metric_mod.auroc(scores, labels))
        except metric_mod.UndefinedMetric as exc:
            raise DomainError(
                f"one-vs-rest AUROC for {domain_id!r} is undefined: {exc}"
            ) from None

    return {
        "n": len(predictions),
        "accuracy": correct / len(predictions),
        "auroc_ovr": aurocs,
        "confusion": confusion,
        "registry_digest": registry_digest(registry),
    }


def registry_digest(registry: DomainRegistry) -> str:
    blob = json.dumps(registry.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# per-domain retrieval view (pooled primary stays D18)
# --------------------------------------------------------------------------- #
def per_domain_endpoints(
    rankings: Mapping[str, Sequence[int]],
    pairs: Sequence[Pair],
    domain_of: Mapping[str, str],
    registry: DomainRegistry,
) -> dict:
    """P1 endpoints pooled (primary) and per domain (diagnostics).

    Same code path as the pooled number — a per-domain row can never disagree
    with the pooled row for the same input, and domains with zero queries are
    reported as absent rather than invented.
    """
    if len({p.query for p in pairs}) != len(pairs):
        raise DomainError("duplicate query in pairs")
    pooled = retrieval_mod.p1_endpoints(rankings, list(pairs))

    by_domain: dict[str, list[Pair]] = {d: [] for d in registry.domain_ids}
    for pair in pairs:
        domain = domain_of.get(pair.query)
        if domain is None:
            raise DomainError(f"no domain for query {pair.query!r}")
        if domain not in by_domain:
            raise DomainError(
                f"query {pair.query!r} carries unregistered domain {domain!r}"
            )
        by_domain[domain].append(pair)

    per_domain: dict[str, dict] = {}
    for domain, domain_pairs in by_domain.items():
        if not domain_pairs:
            per_domain[domain] = {"n_queries": 0, "endpoints": None}
            continue
        domain_rankings = {p.query: rankings[p.query] for p in domain_pairs}
        result = retrieval_mod.p1_endpoints(domain_rankings, domain_pairs)
        per_domain[domain] = {
            "n_queries": len(domain_pairs),
            "endpoints": result["endpoints"],
            "rank_distribution": result["rank_distribution"],
        }
    return {"pooled": pooled, "per_domain": per_domain}
