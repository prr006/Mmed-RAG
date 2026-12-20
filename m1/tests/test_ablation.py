"""Ablation reporting tests — pairing, kinds, CIs, McNemar/Holm, refusal paths.

GATE: G-METRICS. Stdlib harness (no pytest).
"""

from __future__ import annotations

from m1.eval.ablation import AblationError, Arm, compare_arms, render_ablation_table

GATE = "G-METRICS"


def _raises(exc_type, fn, *, match: str | None = None):
    try:
        fn()
    except exc_type as exc:
        if match is not None:
            assert match in str(exc), f"expected {match!r} in: {exc}"
        return exc
    raise AssertionError(f"{exc_type.__name__} was not raised")


def _binary_arms():
    # paper-shaped: control4/10, +adaptive-k 7/10, +evidence 9/10
    return [
        Arm("no_rag", {f"q{i}": 1.0 if i < 4 else 0.0 for i in range(10)}),
        Arm("adaptive_k", {f"q{i}": 1.0 if i < 7 else 0.0 for i in range(10)}),
        Arm("full", {f"q{i}": 1.0 if i < 9 else 0.0 for i in range(10)}),
    ]


def test_binary_comparison_reports_paired_statistics() -> None:
    result = compare_arms(_binary_arms(), baseline="no_rag", kind="binary")
    assert result["n"] == 10
    by_name = {row["arm"]: row for row in result["rows"]}
    assert by_name["no_rag"]["is_baseline"] is True
    assert by_name["full"]["mean"] == 0.9
    assert abs(by_name["full"]["delta_vs_baseline"] - 0.5) < 1e-12
    # full wins on 5 items, loses on 0 → exact McNemar on 5 discordants
    assert by_name["full"]["discordant"] == {"arm_wins": 5, "arm_loses": 0}
    assert by_name["full"]["mcnemar_p"] == 0.0625          # 2 * (1/2)^5
    assert by_name["adaptive_k"]["holm_reject_0.05"] is False
    assert by_name["full"]["holm_reject_0.05"] is False    # 0.0625 > 0.05/2
    assert by_name["no_rag"]["mcnemar_p"] is None


def test_continuous_comparison_uses_paired_bootstrap_only() -> None:
    arms = [
        Arm("base", {f"q{i}": float(i) for i in range(20)}),
        Arm("plus", {f"q{i}": float(i) + 1.0 for i in range(20)}),
    ]
    result = compare_arms(arms, baseline="base", kind="continuous")
    row = result["rows"][1]
    assert row["delta_vs_baseline"] == 1.0
    low, high = row["delta_ci95"]
    assert low <= 1.0 <= high
    assert "mcnemar_p" not in row                      # never a p-value for continuous
    # deterministic under a fixed seed
    again = compare_arms(arms, baseline="base", kind="continuous")
    assert again["rows"][1]["delta_ci95"] == row["delta_ci95"]


def test_pairing_is_enforced_never_intersected() -> None:
    arms = [
        Arm("a", {"q1": 1.0, "q2": 0.0}),
        Arm("b", {"q1": 1.0, "q3": 0.0}),
    ]
    _raises(AblationError, match="different items",
            fn=lambda: compare_arms(arms, baseline="a", kind="binary"))
    _raises(AblationError, match="baseline",
            fn=lambda: compare_arms(arms[:1], baseline="ghost", kind="binary"))


def test_kind_and_shape_refusals() -> None:
    _raises(AblationError, match="kind",
            fn=lambda: compare_arms(_binary_arms(), baseline="no_rag", kind="auc"))
    _raises(AblationError, match="no arms",
            fn=lambda: compare_arms([], baseline="x", kind="binary"))
    _raises(AblationError, match="empty row",
            fn=lambda: Arm("empty", {}))
    _raises(AblationError, match="non-numeric",
            fn=lambda: Arm("bad", {"q1": "1.0"}))       # type: ignore[dict-item]
    _raises(AblationError, match="duplicate arm",
            fn=lambda: compare_arms(
                [Arm("x", {"q1": 1.0}), Arm("x", {"q1": 0.0})],
                baseline="x", kind="binary",
            ))
    # binary kind refuses non-0/1 values
    _raises(AblationError, match="non-0/1",
            fn=lambda: compare_arms(
                [
                    Arm("base", {"q1": 0.0, "q2": 1.0}),
                    Arm("float", {"q1": 0.5, "q2": 1.0}),
                ],
                baseline="base", kind="binary",
            ))
    _raises(AblationError, match="empty",
            fn=lambda: compare_arms(
                [Arm("base", {"q1": 1.0}), Arm("b", {"q1": 1.0})],
                baseline="base", kind="binary",
            ) if False else compare_arms(
                [Arm("base", {})], baseline="base", kind="binary"
            ))


def test_render_table_is_markdown_and_covers_every_arm() -> None:
    result = compare_arms(_binary_arms(), baseline="no_rag", kind="binary")
    table = render_ablation_table(result)
    assert table.startswith("| arm |")
    assert table.count("\n") == len(result["rows"]) + 2   # header + separator + rows
    for name in ("no_rag", "adaptive_k", "full"):
        assert name in table
    assert "McNemar p" in table and "Holm reject" in table

    continuous = compare_arms(
        [
            Arm("base", {"q1": 1.0, "q2": 2.0}),
            Arm("plus", {"q1": 1.5, "q2": 2.5}),
        ],
        baseline="base", kind="continuous",
    )
    table2 = render_ablation_table(continuous)
    assert "McNemar" not in table2
