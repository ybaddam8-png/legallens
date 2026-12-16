import csv
import io
from collections.abc import Sequence

from legallens.evaluation.regen_eval import ArmRow, Summary

HEAD = ("view", "arm", "clauses", "displayed", "scored", "unsupported", "rate", "ci_low",
        "ci_high", "removed", "retained_vs_round0", "supported_lost", "empty_clauses",
        "diff_vs_no_verifier", "diff_low", "diff_high", "dropped_resamples")


def _f(x: float) -> str:
    return "n/a" if x != x else f"{x:.3f}"


def table(rows: Sequence[ArmRow]) -> list[list[str]]:
    out = []
    for r in rows:
        t = r.totals
        retained = t["displayed"] / t["round0_n"] if t["round0_n"] else float("nan")
        out.append([
            r.view, r.arm, str(r.n_clauses), str(t["displayed"]), str(t["scored"]),
            str(t["unsupported"]), _f(r.rate.rate), _f(r.rate.low), _f(r.rate.high),
            str(t["removed"]), _f(retained), str(t["round0_supported"] - t["supported"]),
            str(t["empty"]), _f(r.diff_vs_no_verifier.rate), _f(r.diff_vs_no_verifier.low),
            _f(r.diff_vs_no_verifier.high), str(max(r.rate.dropped, r.diff_vs_no_verifier.dropped)),
        ])
    return out


def to_csv(rows: Sequence[ArmRow]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(HEAD)
    w.writerows(table(rows))
    return buf.getvalue()


def to_markdown(rows: Sequence[ArmRow], summary: Summary) -> str:
    lines = [
        "# Regeneration ablation (eval clauses)", "",
        f"clauses={summary.clauses} regenerated={summary.regenerated} "
        f"partially_verified={summary.partially_verified} retries_used={summary.retries_used}",
        "",
        "rate = human-unsupported / displayed non-skip claims; 95% bootstrap CI resampled by "
        "clause (seed 42, 1000). Removing claims lowers the rate by itself: read it with "
        "removed, retained_vs_round0, supported_lost (round 0 human-supported minus displayed "
        "human-supported, signed) and empty_clauses. flag_only_all equals no_verifier by "
        "construction.", "",
        "| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD),
    ]
    lines += ["| " + " | ".join(r) + " |" for r in table(rows)]
    return "\n".join(lines) + "\n"
