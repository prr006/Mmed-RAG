"""Ablation reporting — paired arms, CIs, McNemar, Holm (paper Table 4 shape).

The paper's ablation (68.99 → 77.12 → 79.56 → 85.80) is a table of *paired*
per-item numbers. This module builds that table from per-item arm values with
the repo's existing statistics (``m1.eval.stats``): paired deltas, bootstrap
CIs, McNemar on binary items, Holm correction across the arm comparisons.

Contracts that make the table trustworthy:

* arms must cover **exactly the same items** — a missing arm value is an error,
  never a silently intersected denominator (the same rule as pooled scoring);
* the metric kind (``binary`` / ``continuous``) is declared per comparison and
  drives which statistics are computed — a continuous arm never gets a
  McNemar p-value;
* nothing here fabricates numbers: an empty input refuses, and every row
  carries n, mean, delta, CI and (for binary) the discordant counts the reader
  needs to audit the test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from m1.data.schema import M1Error
from m1.eval import stats as stats_mod


class AblationError(M1Error):
    """An ablation comparison is malformed (coverage, kind, or emptiness)."""


@dataclass(frozen=True, slots=True)
class Arm:
    """One ablation arm: name + per-item scores (higher = better)."""

    name: str
    values: Mapping[str, float]

    def __post_init__(self) -> None:
        if not self.name:
            raise AblationError("arm name is empty")
        if not self.values:
            raise AblationError(f"arm {self.name!r} has no values — refusing an empty row")
        for item, value in self.values.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise AblationError(
                    f"arm {self.name!r} item {item!r}: non-numeric value {value!r}"
                )


def compare_arms(
    arms: Sequence[Arm],
    *,
    baseline: str,
    kind: str,
    seed: int = 20251219,
    n_boot: int = 2000,
) -> dict:
    """Paired comparison of every arm against ``baseline``.

    ``kind`` is ``"binary"`` (0/1 per item → McNemar + Holm) or
    ``"continuous"`` (means + paired bootstrap CI only).
    """
    if kind not in ("binary", "continuous"):
        raise AblationError(f"kind must be 'binary' or 'continuous', got {kind!r}")
    if not arms:
        raise AblationError("no arms to compare")
    names = [arm.name for arm in arms]
    if len(set(names)) != len(names):
        raise AblationError(f"duplicate arm name(s): {sorted(names)}")
    if baseline not in names:
        raise AblationError(
            f"baseline {baseline!r} not among arms {names}"
        )

    base = next(arm for arm in arms if arm.name == baseline)
    base_items = set(base.values)
    for arm in arms:
        if set(arm.values) != base_items:
            missing = sorted(base_items - set(arm.values))[:5]
            extra = sorted(set(arm.values) - base_items)[:5]
            raise AblationError(
                f"arm {arm.name!r} covers different items than {baseline!r}: "
                f"missing {missing}, extra {extra} — paired comparison refused"
            )
    if kind == "binary":
        for arm in arms:
            bad = sorted(
                item for item, value in arm.values.items() if value not in (0, 1)
            )
            if bad:
                raise AblationError(
                    f"arm {arm.name!r}: binary kind but non-0/1 value for {bad[:5]}"
                )

    rows = []
    pvalues: list[float] = []
    for arm in arms:
        deltas = [arm.values[item] - base.values[item] for item in sorted(base_items)]
        mean_delta = sum(deltas) / len(deltas)
        interval = stats_mod.bootstrap_ci(
            deltas, stats_mod.mean, n_resamples=n_boot, seed=seed
        )
        row = {
            "arm": arm.name,
            "n": len(base_items),
            "mean": sum(arm.values.values()) / len(arm.values),
            "delta_vs_baseline": mean_delta,
            "delta_ci95": [interval.low, interval.high],
            "is_baseline": arm.name == baseline,
        }
        if kind == "binary":
            wins = sum(
                1
                for item in base_items
                if arm.values[item] == 1 and base.values[item] == 0
            )
            losses = sum(
                1
                for item in base_items
                if arm.values[item] == 0 and base.values[item] == 1
            )
            row["discordant"] = {"arm_wins": wins, "arm_loses": losses}
            if arm.name == baseline:
                row["mcnemar_p"] = None
            else:
                _statistic, p = stats_mod.mcnemar(wins, losses)
                row["mcnemar_p"] = p
                pvalues.append(p)
        rows.append(row)

    if pvalues:
        rejected = stats_mod.holm(pvalues, alpha=0.05)
        non_baseline = [r for r in rows if not r["is_baseline"]]
        for row, keep in zip(non_baseline, rejected):
            row["holm_reject_0.05"] = bool(keep)

    return {"kind": kind, "baseline": baseline, "n": len(base_items), "rows": rows}


def render_ablation_table(result: dict) -> str:
    """Markdown table — n, mean, Δ, CI, and (binary) p/Holm for the report."""
    kind = result["kind"]
    lines = [
        f"| arm | n | mean | Δ vs {result['baseline']} | 95% CI |"
        + (" McNemar p | Holm reject |" if kind == "binary" else ""),
        "|---" * (6 if kind == "binary" else 5) + "|",
    ]
    for row in result["rows"]:
        line = (
            f"| {row['arm']} | {row['n']} | {row['mean']:.4f} "
            f"| {row['delta_vs_baseline']:+.4f} "
            f"| [{row['delta_ci95'][0]:+.4f}, {row['delta_ci95'][1]:+.4f}] |"
        )
        if kind == "binary":
            p = row.get("mcnemar_p")
            p_text = "—" if p is None else f"{p:.4g}"
            holm = row.get("holm_reject_0.05")
            holm_text = "—" if holm is None else ("yes" if holm else "no")
            line += f" {p_text} | {holm_text} |"
        lines.append(line)
    return "\n".join(lines) + "\n"
