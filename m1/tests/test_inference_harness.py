"""RAG / no-RAG harness tests — packets, prompts, refusals, judge discipline.

GATE: G-RETR. Stdlib harness (no pytest). The generative model and the judge
are external dependencies; the suite proves the harness refuses to substitute
one.
"""

from __future__ import annotations

from m1.inference import harness as H

GATE = "G-RETR"


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


def _packet() -> H.EvidencePacket:
    return H.EvidencePacket(
        query_id="q1",
        document_ids=("100", "101"),
        texts=("glaucoma disc report", "cup ratio note"),
        k=5,
        corpus_artifact_sha256="a" * 64,
        rankings_digest="b" * 64,
    )


def test_packet_alignment_and_bounds() -> None:
    packet = _packet()
    assert packet.digest == _packet().digest          # deterministic
    _raises(H.InferenceError, match="aligned",
            fn=lambda: H.EvidencePacket("q", ("1",), ("a", "b"), k=2))
    _raises(H.InferenceError, match="exceed k",
            fn=lambda: H.EvidencePacket("q", ("1", "2"), ("a", "b"), k=1))
    _raises(H.InferenceError, match="duplicate document",
            fn=lambda: H.EvidencePacket("q", ("1", "1"), ("a", "b"), k=2))
    _raises(H.InferenceError, match="k must be",
            fn=lambda: H.EvidencePacket("q", (), (), k=-1))
    _raises(H.InferenceError, match="gamma",
            fn=lambda: H.EvidencePacket("q", (), (), k=0, gamma=-0.1))


def test_rag_and_no_rag_requests_are_firewalled() -> None:
    packet = _packet()
    rag = H.InferenceRequest("r1", "q1", "Is there glaucoma?", H.RAG, packet=packet)
    assert rag.packet is not None
    _raises(H.InferenceError, match="without an evidence packet",
            fn=lambda: H.InferenceRequest("r2", "q2", "q?", H.RAG))
    _raises(H.InferenceError, match="must not carry evidence",
            fn=lambda: H.InferenceRequest(
                "r3", "q1", "q?", H.NO_RAG, packet=packet
            ))
    _raises(H.InferenceError, match="not in",
            fn=lambda: H.InferenceRequest("r4", "q1", "q?", "cot"))
    _raises(H.InferenceError, match="empty question",
            fn=lambda: H.InferenceRequest("r5", "q1", "   ", H.NO_RAG))
    _raises(H.InferenceError, match="is for query",
            fn=lambda: H.InferenceRequest(
                "r6", "q9", "q?", H.RAG, packet=packet
            ))


def test_prompt_differs_only_by_the_evidence_block() -> None:
    packet = _packet()
    rag = H.InferenceRequest("r1", "q1", "Is there glaucoma?", H.RAG, packet=packet)
    control = H.InferenceRequest("r2", "q1", "Is there glaucoma?", H.NO_RAG)
    rag_prompt = H.build_prompt(rag)
    no_rag_prompt = H.build_prompt(control)
    assert rag_prompt != no_rag_prompt
    assert "glaucoma disc report" in rag_prompt
    assert "glaucoma disc report" not in no_rag_prompt
    # same question line in both — evidence is the only difference
    assert "Question: Is there glaucoma?" in rag_prompt
    assert "Question: Is there glaucoma?" in no_rag_prompt
    assert H.prompt_digest(rag) == H.prompt_digest(
        H.InferenceRequest("r1", "q1", "Is there glaucoma?", H.RAG, packet=_packet())
    )


def test_default_backend_refuses_by_name() -> None:
    backend = H.UnavailableBackend("LLaVA-Med weights were never released")
    request = H.InferenceRequest("r1", "q1", "q?", H.NO_RAG)
    _raises(
        H.InferenceUnavailableError,
        lambda: backend.complete(H.build_prompt(request)),
        match="methodology",
    )


def test_run_requests_stamps_digests_and_rejects_duplicates() -> None:
    packet = _packet()
    requests = [
        H.InferenceRequest("r1", "q1", "Is there glaucoma?", H.RAG, packet=packet),
        H.InferenceRequest("r2", "q1", "Is there glaucoma?", H.NO_RAG),
    ]

    class Echo:
        model = "echo-judge-never-used-for-accuracy"

        def complete(self, prompt: str) -> str:
            return f"answer:{len(prompt)}"

    results = H.run_requests(requests, backend=Echo(), model_id="echo")
    assert len(results) == 2
    assert results[0].evidence_sha256 == packet.digest
    assert results[1].evidence_sha256 is None
    assert all(r.prompt_sha256 for r in results)
    assert results[0].condition == H.RAG and results[1].condition == H.NO_RAG

    _raises(H.InferenceError, match="duplicate request_id",
            fn=lambda: H.run_requests(
                requests + [requests[0]], backend=Echo(), model_id="echo"
            ))
    _raises(H.InferenceError, match="no requests",
            fn=lambda: H.run_requests([], backend=Echo(), model_id="echo"))

    class Empty:
        def complete(self, prompt: str) -> str:
            return "  "

    _raises(H.InferenceError, match="no text",
            fn=lambda: H.run_requests(requests, backend=Empty(), model_id="x"))


def test_evaluation_refuses_without_a_judge() -> None:
    results = [
        H.InferenceResult(
            request_id="r1",
            condition=H.RAG,
            prompt_sha256="a" * 64,
            evidence_sha256="b" * 64,
            model_id="m",
            output_text="yes",
            latency_s=0.1,
        )
    ]
    _raises(
        H.InferenceUnavailableError,
        lambda: H.evaluate_results(results, judge=None, questions={"r1": "q?"}),
        match="external dependency",
    )
    # with a supplied judge: means per condition + paired delta, no guessing
    pair = results + [
        H.InferenceResult(
            request_id="r2",
            condition=H.NO_RAG,
            prompt_sha256="c" * 64,
            evidence_sha256=None,
            model_id="m",
            output_text="no",
            latency_s=0.1,
        )
    ]

    def judge(question: str, output: str) -> float:
        return 1.0 if output == "yes" else 0.0

    report = H.evaluate_results(pair, judge=judge, questions={"r1": "q?", "r2": "q?"})
    assert report["means"] == {H.NO_RAG: 0.0, H.RAG: 1.0}
    assert report["rag_minus_no_rag"] == 1.0
    _raises(H.InferenceError, match="no question recorded",
            fn=lambda: H.evaluate_results(pair, judge=judge, questions={}))
    _raises(H.InferenceError, match="[0, 1]",
            fn=lambda: H.evaluate_results(
                pair, judge=lambda q, o: 4.2, questions={"r1": "q?", "r2": "q?"}
            ))
    _raises(H.InferenceError, match="no results",
            fn=lambda: H.evaluate_results([], judge=judge, questions={}))
