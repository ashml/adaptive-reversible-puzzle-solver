import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_reports(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def mean(xs):
    xs = list(xs)
    return sum(xs) / max(1, len(xs))


def weighted_mean(items, value_key, weights):
    total_w = sum(weights)
    if total_w <= 0.0:
        return mean(float(x.get(value_key, 0.0)) for x in items)
    return sum(float(x.get(value_key, 0.0)) * w for x, w in zip(items, weights)) / total_w


def item_weight(item, use_diagnostic, diagnostic_floor):
    base = float(item.get("weight", 1.0))
    if base <= 0.0:
        return 0.0
    if not use_diagnostic:
        return base
    dv = float(item.get("diagnostic_value", 1.0))
    return base * max(float(diagnostic_floor), dv)


def summarize(rows, use_diagnostic=True, diagnostic_floor=0.05):
    grouped = defaultdict(list)
    for r in rows:
        key = (r.get("submit", ""), r.get("family", r.get("env_id", "")), r.get("tier", ""))
        grouped[key].append(r)
    out = []
    for (submit, family, tier), items in sorted(grouped.items()):
        effective_weights = [item_weight(x, use_diagnostic=use_diagnostic, diagnostic_floor=diagnostic_floor) for x in items]
        weighted_n = sum(1 for w in effective_weights if w > 0.0)
        weight_sum = sum(effective_weights)
        out.append({
            "submit": submit,
            "family": family,
            "tier": tier,
            "n": len(items),
            "weighted_n": weighted_n,
            "weight_sum": round(weight_sum, 6),
            "score": weighted_mean(items, "score", effective_weights),
            "solved_rate": weighted_mean(items, "solved_rate", effective_weights),
            "valid_rate": weighted_mean(items, "valid_rate", effective_weights),
            "time_sec": weighted_mean(items, "time_sec", effective_weights),
            "diagnostic_value": weighted_mean(items, "diagnostic_value", [1.0] * len(items)),
            "too_easy": sum(1 for x in items if x.get("too_easy")),
        })
    return out


def summarize_overall(rows, use_diagnostic=True, diagnostic_floor=0.05):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r.get("submit", "")].append(r)
    out = []
    for submit, items in sorted(grouped.items()):
        effective_weights = [item_weight(x, use_diagnostic=use_diagnostic, diagnostic_floor=diagnostic_floor) for x in items]
        out.append({
            "submit": submit,
            "n": len(items),
            "weighted_n": sum(1 for w in effective_weights if w > 0.0),
            "weight_sum": round(sum(effective_weights), 6),
            "score": weighted_mean(items, "score", effective_weights),
            "solved_rate": weighted_mean(items, "solved_rate", effective_weights),
            "valid_rate": weighted_mean(items, "valid_rate", effective_weights),
            "time_sec": weighted_mean(items, "time_sec", effective_weights),
            "diagnostic_value": weighted_mean(items, "diagnostic_value", [1.0] * len(items)),
            "too_easy": sum(1 for x in items if x.get("too_easy")),
        })
    return out


def regressions(rows, baseline, candidate, min_delta, skip_too_easy=True):
    by_env = defaultdict(dict)
    for r in rows:
        by_env[(r.get("env_id", ""), r.get("family", ""), r.get("tier", ""))][r.get("submit", "")] = r
    regs = []
    wins = []
    for (env_id, family, tier), vals in by_env.items():
        if baseline not in vals or candidate not in vals:
            continue
        b = vals[baseline]
        c = vals[candidate]
        if skip_too_easy and bool(b.get("too_easy") and c.get("too_easy")):
            continue
        delta = float(c.get("score", 0.0)) - float(b.get("score", 0.0))
        row = {
            "env_id": env_id,
            "family": family,
            "tier": tier,
            "baseline_score": b.get("score", 0.0),
            "candidate_score": c.get("score", 0.0),
            "delta": delta,
            "baseline_solved": b.get("solved_rate", 0.0),
            "candidate_solved": c.get("solved_rate", 0.0),
            "baseline_time": b.get("time_sec", 0.0),
            "candidate_time": c.get("time_sec", 0.0),
            "diagnostic_value": max(float(b.get("diagnostic_value", 0.0)), float(c.get("diagnostic_value", 0.0))),
            "too_easy": bool(b.get("too_easy") and c.get("too_easy")),
        }
        if delta <= -abs(min_delta):
            regs.append(row)
        elif delta >= abs(min_delta):
            wins.append(row)
    regs.sort(key=lambda x: x["delta"])
    wins.sort(key=lambda x: -x["delta"])
    return regs, wins


def print_table(title, rows, columns, limit=None):
    print("\n" + title)
    rows = rows[:limit] if limit else rows
    if not rows:
        print("(none)")
        return
    widths = {c: max(len(c), *(len(format_value(r.get(c))) for r in rows)) for c in columns}
    print("  ".join(c.ljust(widths[c]) for c in columns))
    for r in rows:
        print("  ".join(format_value(r.get(c)).ljust(widths[c]) for c in columns))


def format_value(v):
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--baseline", default="")
    ap.add_argument("--candidate", default="")
    ap.add_argument("--min_delta", type=float, default=0.05)
    ap.add_argument("--skip_too_easy", action="store_true")
    ap.add_argument("--no_diagnostic_weight", action="store_true")
    ap.add_argument("--diagnostic_floor", type=float, default=0.05)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = load_reports(args.report)
    use_diagnostic = not bool(args.no_diagnostic_weight)
    summary = summarize(rows, use_diagnostic=use_diagnostic, diagnostic_floor=args.diagnostic_floor)
    overall = summarize_overall(rows, use_diagnostic=use_diagnostic, diagnostic_floor=args.diagnostic_floor)
    print_table(
        "Summary",
        summary,
        ["submit", "family", "tier", "n", "weighted_n", "weight_sum", "score", "solved_rate", "time_sec", "diagnostic_value", "too_easy"],
    )
    print_table(
        "Overall",
        overall,
        ["submit", "n", "weighted_n", "weight_sum", "score", "solved_rate", "time_sec", "diagnostic_value", "too_easy"],
    )

    obj = {"summary": summary, "overall": overall}
    if args.baseline and args.candidate:
        regs, wins = regressions(rows, args.baseline, args.candidate, args.min_delta, skip_too_easy=bool(args.skip_too_easy))
        obj["regressions"] = regs
        obj["wins"] = wins
        cols = ["env_id", "family", "tier", "baseline_score", "candidate_score", "delta", "diagnostic_value", "baseline_time", "candidate_time"]
        print_table("Regressions", regs, cols, limit=20)
        print_table("Wins", wins, cols, limit=20)

    if args.out:
        Path(args.out).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
