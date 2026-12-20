"""Domain routing tests — registry, refusals, classifier eval, per-domain views.

GATE: G-RETR. Stdlib harness (no pytest). The classifier's *weights* are an
external dependency (never released); everything evaluated here is the
operator-supplied prediction interface.
"""

from __future__ import annotations

from m1.eval.retrieval import Pair
from m1.routing import domain as R

GATE = "G-RETR"


def _registry(default: str | None = None) -> R.DomainRegistry:
    return R.DomainRegistry(
        bindings=(
            R.RetrieverBinding(
                domain_id="ophthalmology",
                corpus_artifact_sha256="a" * 64,
                retriever_id="rn50-fairvlmed",
            ),
            R.RetrieverBinding(
                domain_id="radiology",
                corpus_artifact_sha256="b" * 64,
                retriever_id="rn50-mimic",
                checkpoint_sha256="c" * 64,
            ),
        ),
        default_domain=default,
    )


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


def test_registry_routes_and_binds() -> None:
    router = R.DomainRouter(_registry())
    binding = router.route("ophthalmology")
    assert binding.retriever_id == "rn50-fairvlmed"
    assert binding.checkpoint_sha256 == ""           # frozen embedding baseline
    batch = router.route_batch(["ophthalmology", "radiology"])
    assert [b.domain_id for b in batch] == ["ophthalmology", "radiology"]


def test_unknown_domain_refuses_without_silent_fallback() -> None:
    router = R.DomainRouter(_registry())
    _raises(R.DomainError, lambda: router.route("dermatology"), match="no silent fallback")
    _raises(R.DomainError, lambda: router.route(""), match="non-empty")
    _raises(R.DomainError, lambda: router.route_batch([]), match="empty routing batch")


def test_default_domain_is_opt_in_and_validated() -> None:
    router = R.DomainRouter(_registry(default="ophthalmology"))
    assert router.route("anything").domain_id == "ophthalmology"
    _raises(R.DomainError, match="not a registered domain",
            fn=lambda: R.DomainRegistry(
                bindings=_registry().bindings, default_domain="ghost"
            ))
    _raises(R.DomainError, match="no domains",
            fn=lambda: R.DomainRegistry(bindings=()))
    _raises(R.DomainError, match="duplicate domain",
            fn=lambda: R.DomainRegistry(bindings=(
                R.RetrieverBinding("x", "1" * 64, "r"),
                R.RetrieverBinding("x", "2" * 64, "r"),
            )))


def test_registry_roundtrip() -> None:
    registry = _registry()
    again = R.DomainRegistry.from_dict(registry.to_dict())
    assert again.domain_ids == registry.domain_ids
    assert R.registry_digest(again) == R.registry_digest(registry)
    _raises(R.DomainError, match="domains",
            fn=lambda: R.DomainRegistry.from_dict({}))
    _raises(R.DomainError, match="missing",
            fn=lambda: R.DomainRegistry.from_dict(
                {"domains": [{"domain_id": "x"}]}
            ))


def test_classifier_evaluation_accuracy_auroc_and_confusion() -> None:
    registry = _registry()
    gold = {0: "ophthalmology", 1: "ophthalmology", 2: "radiology", 3: "radiology"}
    predictions = [
        R.DomainPrediction(0, {"ophthalmology": 0.9, "radiology": 0.1}, "ophthalmology"),
        R.DomainPrediction(1, {"ophthalmology": 0.7, "radiology": 0.3}, "ophthalmology"),
        R.DomainPrediction(2, {"ophthalmology": 0.2, "radiology": 0.8}, "radiology"),
        R.DomainPrediction(3, {"ophthalmology": 0.4, "radiology": 0.6}, "radiology"),
    ]
    report = R.evaluate_domain_classifier(predictions, gold, registry)
    assert report["n"] == 4
    assert report["accuracy"] == 1.0
    assert report["auroc_ovr"]["ophthalmology"] == 1.0
    assert report["auroc_ovr"]["radiology"] == 1.0
    assert report["confusion"]["radiology"]["radiology"] == 2
    assert report["registry_digest"] == R.registry_digest(registry)


def test_classifier_evaluation_refusals() -> None:
    registry = _registry()
    good = R.DomainPrediction(0, {"ophthalmology": 0.9, "radiology": 0.1}, "ophthalmology")
    # argmax must match the claimed prediction
    _raises(R.DomainError, match="argmax",
            fn=lambda: R.DomainPrediction(
                0, {"ophthalmology": 0.2, "radiology": 0.8}, "ophthalmology"
            ).validate(registry))
    # coverage must match gold exactly
    _raises(R.DomainError, match="coverage",
            fn=lambda: R.evaluate_domain_classifier([good], {0: "ophthalmology", 1: "radiology"}, registry))
    _raises(R.DomainError, match="duplicate",
            fn=lambda: R.evaluate_domain_classifier([good, good], {0: "ophthalmology"}, registry))
    # unregistered gold domain
    _raises(R.DomainError, match="not registered",
            fn=lambda: R.evaluate_domain_classifier(
                [good], {0: "ophthalmology"}, _registry()
            ) if False else R.evaluate_domain_classifier(
                [R.DomainPrediction(0, {"ophthalmology": 1.0}, "ophthalmology")],
                {0: "dermatology"},
                _registry(),
            ))
    # one-class gold → AUROC undefined → named refusal, not a fabricated 0.5
    _raises(R.DomainError, match="undefined",
            fn=lambda: R.evaluate_domain_classifier(
                [
                    R.DomainPrediction(0, {"ophthalmology": 0.9, "radiology": 0.1}, "ophthalmology"),
                    R.DomainPrediction(1, {"ophthalmology": 0.6, "radiology": 0.4}, "ophthalmology"),
                ],
                {0: "ophthalmology", 1: "ophthalmology"},
                registry,
            ))
    # scores must be probabilities in [0, 1]
    _raises(R.DomainError, match="[0, 1]",
            fn=lambda: R.DomainPrediction(
                0, {"ophthalmology": 7.0, "radiology": 0.1}, "ophthalmology"
            ).validate(registry))


def test_per_domain_endpoints_share_the_pooled_implementation() -> None:
    registry = _registry()
    pairs = [Pair(query=str(i), document=str(100 + i)) for i in range(6)]
    # one ordered list: paired doc 100+i sits at position i → ranks 1..6
    base = [100, 101, 102, 103, 104, 105]
    rankings = {str(i): list(base) for i in range(6)}
    domain_of = {
        "0": "ophthalmology", "1": "ophthalmology", "2": "ophthalmology",
        "3": "radiology", "4": "radiology", "5": "radiology",
    }
    result = R.per_domain_endpoints(rankings, pairs, domain_of, registry)
    assert result["pooled"]["endpoints"]["recall@5"] == 5 / 6
    assert result["per_domain"]["ophthalmology"]["n_queries"] == 3
    # per-domain R@1: ophthalmology has ranks 1,2,3 → 1/3; radiology 4,5,6 → 0
    assert abs(
        result["per_domain"]["ophthalmology"]["endpoints"]["recall@1"] - 1 / 3
    ) < 1e-12
    assert result["per_domain"]["radiology"]["endpoints"]["recall@1"] == 0.0

    # missing / unknown domains refuse
    _raises(R.DomainError, match="no domain",
            fn=lambda: R.per_domain_endpoints(
                rankings, pairs, {"0": "ophthalmology"}, registry
            ))
    _raises(R.DomainError, match="unregistered",
            fn=lambda: R.per_domain_endpoints(
                rankings, pairs,
                {**{str(i): "dermatology" for i in range(6)}},
                registry,
            ))
    _raises(R.DomainError, match="duplicate query",
            fn=lambda: R.per_domain_endpoints(
                rankings, pairs + [pairs[0]], domain_of, registry
            ))


def test_empty_domain_reports_absent_not_invented() -> None:
    registry = R.DomainRegistry(
        bindings=(
            R.RetrieverBinding("ophthalmology", "a" * 64, "r1"),
            R.RetrieverBinding("radiology", "b" * 64, "r2"),
        )
    )
    pairs = [Pair(query="0", document="100")]
    rankings = {"0": [100]}
    result = R.per_domain_endpoints(
        rankings, pairs, {"0": "ophthalmology"}, registry
    )
    assert result["per_domain"]["radiology"] == {"n_queries": 0, "endpoints": None}
