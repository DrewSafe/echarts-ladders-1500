"""Measure the held-out Qwen ladder among families without length errors."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[int(q * (len(values) - 1))]


def summarize(families: list[list[dict]]) -> dict:
    level_mean = [sum(row[level]["ECF"] for row in families) / len(families) for level in range(5)]
    conditional_mean = []
    for level in range(5):
        executable = [row[level]["ECF"] for row in families if row[level]["ExecRate"]]
        conditional_mean.append(sum(executable) / len(executable))
    slope = sum(
        sum((level - 2) * row[level]["ECF"] for level in range(5)) / 10
        for row in families
    ) / len(families)
    return {
        "level_ecf": level_mean,
        "level_ecf_given_execution": conditional_mean,
        "l4_minus_l0_ecf": level_mean[4] - level_mean[0],
        "l4_minus_l0_ecf_given_execution": conditional_mean[4] - conditional_mean[0],
        "within_family_slope_per_level": slope,
    }


def summarize_type_macro(by_type: dict[str, list[list[dict]]]) -> dict:
    level_mean = [
        sum(
            sum(family[level]["ECF"] for family in group) / len(group)
            for group in by_type.values()
        ) / len(by_type)
        for level in range(5)
    ]
    return {
        "level_ecf": level_mean,
        "l4_minus_l0_ecf": level_mean[4] - level_mean[0],
        "within_family_slope_per_level": sum(
            (level - 2) * level_mean[level] for level in range(5)
        ) / 10,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta = {row["id"]: row for row in jsonl(args.bundle / "data/splits.jsonl")}
    predictions = jsonl(args.bundle / "results/qwen_full/predictions.jsonl")
    scores = {row["id"]: row for row in jsonl(args.bundle / "results/qwen_full/scores.jsonl")}
    assert len(predictions) == len(scores) == 1200
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in predictions:
        ident = row["id"]
        grouped[meta[ident]["template_family_id"]].append(row)
    assert len(grouped) == 240

    eligible: dict[str, list[list[dict]]] = defaultdict(list)
    for rows in grouped.values():
        rows.sort(key=lambda row: meta[row["id"]]["ladder_level"])
        assert len(rows) == 5 and [meta[row["id"]]["ladder_level"] for row in rows] == list(range(5))
        if any(row.get("error_category") == "length" for row in rows):
            continue
        chart_type = meta[rows[0]["id"]]["chart_type"]
        eligible[chart_type].append([scores[row["id"]] for row in rows])
    families = [row for chart_type in sorted(eligible) for row in eligible[chart_type]]
    assert len(families) == 118 and len(eligible) == 12
    point = summarize(families)
    macro_point = summarize_type_macro(eligible)

    draws = 5000
    rng = random.Random(20261210)
    boot = {key: [] for key in ("l4_minus_l0_ecf", "l4_minus_l0_ecf_given_execution", "within_family_slope_per_level")}
    macro_boot = {key: [] for key in ("l4_minus_l0_ecf", "within_family_slope_per_level")}
    for _ in range(draws):
        by_type_sample = {
            chart_type: [group[rng.randrange(len(group))] for _ in group]
            for chart_type, group in sorted(eligible.items())
        }
        sample = [row for group in by_type_sample.values() for row in group]
        result = summarize(sample)
        for key in boot:
            boot[key].append(result[key])
        macro_result = summarize_type_macro(by_type_sample)
        for key in macro_boot:
            macro_boot[key].append(macro_result[key])
    report = {
        "status": "post_review_supplemental_analysis",
        "original_test_cases": 1200,
        "original_test_families": 240,
        "eligible_families": len(families),
        "eligible_cases": len(families) * 5,
        "eligible_families_by_chart_type": dict(sorted(Counter({k: len(v) for k, v in eligible.items()}).items())),
        "selection": "all five outputs in a family have no length error; selected after generation",
        "bootstrap": "5,000 family resamples within chart type; paired levels retained",
        "primary_aggregation": "chart-type macro mean, matching the paper",
        "type_macro": {
            "point_estimate": macro_point,
            "ci95": {
                key: [percentile(values, 0.025), percentile(values, 0.975)]
                for key, values in macro_boot.items()
            },
        },
        "family_micro_diagnostic": {
            "point_estimate": point,
            "ci95": {
                key: [percentile(values, 0.025), percentile(values, 0.975)]
                for key, values in boot.items()
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
