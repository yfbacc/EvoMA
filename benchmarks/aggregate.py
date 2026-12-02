"""Compute EvoVideoBench macro scores from entity-level judgment CSVs."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

CATEGORIES = {"character": "character", "environment": "scene", "noteworthy": "object"}


def group_by(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def score(row, axis):
    value = float(row[axis])
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid {axis} score {value}")
    return value


def weighted_items(rows):
    """Give categories, their cases, each case's shots and each shot's items equal weight."""
    categories = group_by(rows, "category")
    for category in categories.values():
        cases = group_by(category, "case_id")
        for case in cases.values():
            shots = group_by(case, "shot")
            for shot in shots.values():
                weight = 1 / (len(categories) * len(cases) * len(shots) * len(shot))
                for row in shot:
                    yield row, weight


def aligned_mean(rows, axis):
    eligible = [row for row in rows if row[axis] not in (None, "")]
    if eligible:
        return math.fsum(weight * score(row, axis) for row, weight in weighted_items(eligible))
    return None


def aggregate(suite, rows):
    if not rows:
        raise ValueError("The selection has no judgments")
    keys = set()
    for row in rows:
        key = (row["method"], row.get("domain"), row["case_id"], int(row["shot"]),
               row["entity_id"], row.get("edit_id"))
        if key in keys or row["category"] not in CATEGORIES:
            raise ValueError(f"Invalid category or duplicate judgment: {key}")
        keys.add(key)
    summaries = []
    for method, methods in group_by(rows, "method").items():
        domains = group_by(methods, "domain") if suite == "long" else {"interactive": methods}
        for domain, group in domains.items():
            item = {"method": method, "domain": domain}
            categories = group_by(group, "category")
            means = []
            for category, label in CATEGORIES.items():
                rs = categories.get(category, [])
                s = aligned_mean(rs, "S")
                item[label + "_S"] = s
                if suite == "long":
                    i = aligned_mean(rs, "I")
                    item[label + "_I"] = i
                    isa = None if i is None or s is None else (i + s) / 2
                    item[label + "_ISA"] = isa
                    means.append(isa)
                else:
                    means.append(s)
            item["mean_ISA" if suite == "long" else "mean_S"] = (
                mean(means) if all(v is not None for v in means) else None
            )
            if suite == "interactive":
                identity = [row for row in group if row.get("domain") == "identity"]
                state_rows = [row for row in group if row.get("domain") != "identity"]
                if identity and state_rows and {r["case_id"] for r in identity} != {r["case_id"] for r in state_rows}:
                    raise ValueError(f"Identity and state judgments must cover the same cases for {method}")
                if identity:
                    for cat, label in CATEGORIES.items():
                        i = aligned_mean([r for r in identity if r["category"] == cat], "I")
                        s = item[label + "_S"]
                        item[label + "_I"] = i
                        item[label + "_ISA"] = (i + s) / 2 if i is not None and s is not None else None
                    for axis in ("I", "ISA"):
                        values = [item[label + "_" + axis] for label in CATEGORIES.values()]
                        item["mean_" + axis] = mean(values) if None not in values else None
                phases = defaultdict(list)
                for row, weight in weighted_items(state_rows):
                    phase = str(row["onset"])
                    if phase not in ("0", "1"):
                        raise ValueError(f"Expected onset 0 or 1, found {phase}")
                    phases[phase].append((row, weight))
                for phase, name in (("1", "onset_S"), ("0", "persist_S")):
                    entries = phases[phase]
                    item[name] = (
                        math.fsum(score(row, "S") * w for row, w in entries)
                        / math.fsum(w for _, w in entries) if entries else None
                    )
            item["cases"] = len({r["case_id"] for r in group})
            item["rows"] = len(group)
            if suite == "long":
                item["pending_rows"] = sum(int(r.get("pending", 0)) for r in group)
            summaries.append(item)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["long", "interactive"], required=True)
    parser.add_argument("--scores", type=Path, nargs="+", required=True, help="One or more judgment CSVs from evaluate.py.")
    args = parser.parse_args()
    rows = []
    for path in args.scores:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    print(json.dumps(aggregate(args.suite, rows), indent=2))


if __name__ == "__main__":
    main()
