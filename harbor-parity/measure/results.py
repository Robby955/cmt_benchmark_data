"""Offline CMT paired receipt audit. Reads JSON, prints a private report, makes no requests."""

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROUNDS = ("round1", "round2", "round3")
SIDES = ("native", "harbor")
STATUSES = ("correct", "incorrect", "ungraded", "missing", "invalid")
SANITY = (1, 4, 9, 16, 37)
MODEL = "deepseek/deepseek-v4.1-flash-1214"
HASH = re.compile("[0-9a-f]{64}")


def require(ok, text):
    if not ok:
        raise ValueError(text)


def read(path):
    require(
        path.is_file() and not path.is_symlink(),
        f"{path.name} missing or not a regular file",
    )
    data = json.loads(path.read_bytes(), parse_float=Decimal)
    require(isinstance(data, dict), f"{path.name} expected a JSON object")
    return data


def load_side(folder, phase, side, ids, seen, hashes, plan):
    result = {}
    expected = {f"cmt-{i:03d}" for i in ids}
    for ending in (".json", ".grade.json"):
        present = {
            p.name.removesuffix(ending)
            for p in folder.glob(f"cmt-[0-9]*{ending}")
            if p.name.removesuffix(ending)[4:].isdigit()
        }
        require(
            present == expected,
            f"{phase}/{side} {ending} coverage {len(present & expected)}/{len(ids)}, missing {sorted(expected - present)}, extra {sorted(present - expected)}",
        )
    for i in ids:
        name = f"cmt-{i:03d}"
        where = f"{phase}/{side}/{name}"
        r = read(folder / (name + ".json"))
        g = read(folder / (name + ".grade.json"))
        require(
            r["side"] == side
            and r["phase"] == phase
            and type(r["index"]) is int
            and type(g["index"]) is int
            and r["index"] == g["index"] == i,
            where + " identity mismatch",
        )
        require(
            g["status"] in STATUSES
            and type(g["reward"]) is int
            and g["reward"] == int(g["status"] == "correct")
            and g.get("answer_sha256", r["answer_sha256"]) == r["answer_sha256"],
            where + " inconsistent grade",
        )
        for k in ("wire_sha256", "request_sha256", "answer_sha256"):
            require(
                isinstance(r[k], str) and HASH.fullmatch(r[k]), where + " invalid " + k
            )
        for k in ("model", "served_model", "provider", "completion_id"):
            require(isinstance(r[k], str) and r[k].strip(), where + " missing " + k)
        require(r["completion_id"] not in seen, where + " duplicate completion ID")
        seen.add(r["completion_id"])
        require(
            r["finish_reason"] in ("stop", "length"),
            where + " failed or unsupported finish reason",
        )
        require(
            all(
                type(r[k]) is int and r[k] >= 0
                for k in ("prompt_tokens", "completion_tokens")
            ),
            where + " invalid token count",
        )
        if g["status"] == "missing" or r.get("no_final_answer"):
            require(
                g["status"] == "missing"
                and r.get("no_final_answer")
                and r["finish_reason"] == "length"
                and r["completion_tokens"] == 65536
                and r["answer_sha256"]
                == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                where + " unexpected missing answer",
            )
        cost = r["cost_usd"]
        require(
            type(cost) in (int, Decimal) and Decimal(cost).is_finite() and cost >= 0,
            where + " invalid cost",
        )
        signature = (r["request_sha256"], r["wire_sha256"])
        require(
            hashes.setdefault(i, signature) == signature,
            where + " request or wire hash mismatch across sides/rounds",
        )
        if plan:
            require(
                plan.get(name) == signature[0],
                where + " differs from offline request hash",
            )
        cross_path = folder / (name + ".cross.json")
        checked = side == "harbor" and cross_path.is_file()
        if checked:
            cross = read(cross_path)
            require(
                cross["index"] == i
                and cross["status"] == g["status"]
                and cross["reward"] == g["reward"]
                and cross["answer_sha256"] == r["answer_sha256"],
                where + " inconsistent independent grade",
            )
        result[i] = {
            **r,
            "status": g["status"],
            "reward": g["reward"],
            "cross_checked": checked,
        }
    return result


def pct(num, den):
    return 100 * num / den if den else None


def counts(rows):
    c = Counter(x["status"] for x in rows)
    graded = c["correct"] + c["incorrect"]
    return {
        "attempts": len(rows),
        "counts": {k: c[k] for k in STATUSES},
        "graded": graded,
        "coverage_pct": pct(graded, len(rows)),
        "accuracy_pct": pct(c["correct"], len(rows)),
        "graded_only_pct": pct(c["correct"], graded),
        "finish_reasons": dict(Counter(x["finish_reason"] for x in rows)),
        "prompt_tokens": sum(x["prompt_tokens"] for x in rows),
        "completion_tokens": sum(x["completion_tokens"] for x in rows),
        "cost_usd": float(sum(Decimal(x["cost_usd"]) for x in rows)),
    }


def stats(values):
    if any(v is None for v in values):
        return {
            "runs_pct": values,
            "mean_pct": None,
            "sample_sem_pp": None,
            "range_pct": None,
        }
    return {
        "runs_pct": values,
        "mean_pct": statistics.mean(values),
        "sample_sem_pp": statistics.stdev(values) / math.sqrt(len(values))
        if len(values) > 1
        else None,
        "range_pct": [min(values), max(values)],
    }


def summarize(batches, phases):
    report = {}
    for side in SIDES:
        per = {phase: counts(list(batches[phase][side].values())) for phase in phases}
        report[side] = {
            "per_phase": per,
            "pooled": counts([r for p in phases for r in batches[p][side].values()]),
            "all_attempts": stats([v["accuracy_pct"] for v in per.values()]),
            "graded_only": stats([v["graded_only_pct"] for v in per.values()]),
        }
    table = Counter()
    different = []
    issues = []
    for p in phases:
        for i, n in batches[p]["native"].items():
            h = batches[p]["harbor"][i]
            same = n["answer_sha256"] == h["answer_sha256"]
            key = {
                (1, 1): "both_correct",
                (0, 0): "both_missed",
                (1, 0): "native_only",
                (0, 1): "harbor_only",
            }[n["reward"], h["reward"]]
            table[key] += 1
            table["identical_answers"] += int(same)
            if n["status"] != h["status"]:
                different.append(
                    {
                        "phase": p,
                        "index": i,
                        "native": n["status"],
                        "harbor": h["status"],
                        "same_answer": same,
                    }
                )
            for row in (n, h):
                if (
                    row["status"] not in ("correct", "incorrect")
                    or row["finish_reason"] != "stop"
                ):
                    issues.append(
                        {
                            "phase": p,
                            "index": i,
                            "side": row["side"],
                            "status": row["status"],
                            "finish_reason": row["finish_reason"],
                        }
                    )
    total = report["native"]["pooled"]["attempts"]
    report["paired"] = {
        "pairs": total,
        "matched_requests": total,
        "harbor_cross_grades": sum(
            r["cross_checked"] for p in phases for r in batches[p]["harbor"].values()
        ),
        **{
            k: table[k]
            for k in (
                "both_correct",
                "both_missed",
                "native_only",
                "harbor_only",
                "identical_answers",
            )
        },
        "reward_disagreements": table["native_only"] + table["harbor_only"],
        "status_differences": different,
        "same_answer_different_status": sum(d["same_answer"] for d in different),
    }
    report["non_graded_or_truncated"] = issues
    report["cost_usd"] = float(
        sum(
            Decimal(r["cost_usd"])
            for p in phases
            for side in SIDES
            for r in batches[p][side].values()
        )
    )
    ranges = [report[s]["all_attempts"]["range_pct"] for s in SIDES]
    report["range_overlap"] = (
        max(r[0] for r in ranges) <= min(r[1] for r in ranges)
        if len(phases) > 1
        else None
    )
    return report


def audit(root, stage, sanity=False, plan=None):
    phases = ROUNDS if stage == "all" else (stage,)
    batches = {}
    seen = set()
    signatures = {}
    for phase in ("sanity",) + phases if sanity else phases:
        indices = SANITY if phase == "sanity" else range(50)
        batches[phase] = {
            s: load_side(root / phase / s, phase, s, indices, seen, signatures, plan)
            for s in SIDES
        }
    for col in (0, 1):
        require(
            len({pair[col] for pair in signatures.values()}) == len(signatures),
            "Different CMT tasks share an identical request hash",
        )
    rows = [
        r for b in batches.values() for taskset in b.values() for r in taskset.values()
    ]
    routes = {(r["model"], r["served_model"], r["provider"]) for r in rows}
    require(len(routes) == 1, "Mixed requested model, served model or provider")
    model, served, provider = routes.pop()
    require(
        model == MODEL and served == MODEL and provider == "DeepInfra",
        "Unexpected model or provider vs planned DeepInfra route",
    )
    report = {
        "scope": stage,
        "model": model,
        "served_model": served,
        "provider": provider,
        "unique_completions": len(seen),
        "preflight_requests_checked": bool(plan),
        "total_cost_usd": float(sum(Decimal(r["cost_usd"]) for r in rows)),
        **summarize(batches, phases),
    }
    if sanity:
        report["sanity"] = summarize(batches, ("sanity",))
    return report


def display(v):
    return "n/a" if v is None else f"{v:.2f}"


def markdown(report):
    print(f"## CMT offline receipt audit · {report['scope']}\n")
    print(
        f"{report['served_model']} via {report['provider']}. "
        f"Included receipts total USD {report['cost_usd']:.9f}.\n"
    )
    print(
        "| Side | Run | Correct / all | Accuracy % | Graded / all | Graded-only % | Ungraded | Missing | Invalid | USD |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for s in SIDES:
        for p, x in report[s]["per_phase"].items():
            c = x["counts"]
            print(
                f"| {s} | {p} | {c['correct']}/{x['attempts']} | {display(x['accuracy_pct'])} | "
                f"{x['graded']}/{x['attempts']} | {display(x['graded_only_pct'])} | "
                f"{c['ungraded']} | {c['missing']} | {c['invalid']} | {x['cost_usd']:.9f} |"
            )
    if report["range_overlap"] is not None:
        print(
            "\nAll-attempt percentages use the mean and sample SEM across the three full runs.\n"
        )
        for s in SIDES:
            r = report[s]["all_attempts"]
            lo, hi = r["range_pct"]
            print(
                f"- {s.capitalize()} {r['mean_pct']:.2f} ± {r['sample_sem_pp']:.2f}% (range {lo:.2f}–{hi:.2f}%). "
                f"Graded-only accuracy pooled across runs was {display(report[s]['pooled']['graded_only_pct'])} "
                f"percent with {report[s]['pooled']['graded']}/{report[s]['pooled']['attempts']} graded."
            )
        print(
            "\nThe run ranges "
            + ("overlap." if report["range_overlap"] else "do not overlap.")
        )
    pair = report["paired"]
    print(
        f"\nAll {pair['pairs']} paired request and wire hashes matched. "
        f"Correctness differed on {pair['reward_disagreements']} pairs "
        f"({pair['native_only']} native only, {pair['harbor_only']} Harbor only). "
        f"{pair['same_answer_different_status']} identical answers received different statuses. "
        f"Checked {pair['harbor_cross_grades']}/{pair['pairs']} Harbor grades against independent grade receipts."
    )
    print(
        "\nAll-attempt accuracy counts every non-correct response as a miss. "
        "Graded-only accuracy excludes ungraded, missing and invalid responses."
    )
    if "sanity" in report:
        print(
            f"\nThe separate sanity run cost USD {report['sanity']['cost_usd']:.9f}. "
            f"Combined receipt cost was USD {report['total_cost_usd']:.9f}."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sanity", *ROUNDS, "all"))
    parser.add_argument(
        "--root",
        type=Path,
        default=HERE / "runs",
        help="Directory containing phase folders",
    )
    parser.add_argument(
        "--include-sanity",
        action="store_true",
        help="For all, audit the pilot separately and include its cost",
    )
    parser.add_argument(
        "--plan", type=Path, help="Optional preflight request-check.json"
    )
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument(
        "--require-cross",
        action="store_true",
        help="Require a matching .cross.json for every Harbor answer",
    )
    args = parser.parse_args()
    if args.include_sanity and args.stage != "all":
        parser.error("--include-sanity requires all")
    try:
        plan = None
        if args.plan:
            records = read(args.plan)["requests"]
            plan = {
                r["task"]: r["original_sha256"]
                for r in records
                if r["original_sha256"] == r["harbor_sha256"]
            }
            require(len(plan) == len(records) == 50, "Invalid preflight request hashes")
        report = audit(args.root, args.stage, args.include_sanity, plan)
        if args.require_cross:
            for section in (report, report.get("sanity")):
                if section:
                    pair = section["paired"]
                    require(
                        pair["harbor_cross_grades"] == pair["pairs"],
                        "Incomplete Harbor cross-grades",
                    )
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(f"Audit incomplete: {exc}")
    if args.markdown:
        markdown(report)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    for section in (report, report.get("sanity")):
        if section and (
            section["paired"]["same_answer_different_status"]
            or any(
                x["status"] == "missing" and x["finish_reason"] != "length"
                for x in section["non_graded_or_truncated"]
            )
        ):
            sys.exit(
                "Audit requires investigation: missing submission or inconsistent grades for identical answers"
            )


if __name__ == "__main__":
    main()
