"""Score post-review Qwen controls without altering the frozen paper reports."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from evaluate_complex_echarts_v3 import evaluate_files
from summarize_ladder_interventions import bootstrap_family, bootstrap_slopes, family_slopes


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/complex_echarts_ladder_replication_v2"
MASTER = ROOT / "data/echarts_complexity_ladders_v2"
OUT = ROOT / "results/rebuttal_controls_v1"
CONDITIONS = ("same_type_level_unranked_pd", "cross_type_level_tfidf_pd")
METRICS = ("ExecRate", "CoreStructF1", "DataF1", "ComponentSat", "ECF", "AllConstraintPass")
COMPARISONS = {
    "direct": ROOT / "results/complex_echarts_ladder_replication_v2/QWEN3_4B_DIRECT_ZERO_SHOT_REPLICATION_scores_v3.jsonl",
    "type_shot1": ROOT / "results/complex_echarts_ladder_interventions_v1/qwen_type_shot1_scores_v3.jsonl",
    "pd_rag1": ROOT / "results/complex_echarts_ladder_interventions_v1/qwen_rag1_pattern_disjoint_scores_v3.jsonl",
    "rag1": ROOT / "results/complex_echarts_ladder_interventions_v1/qwen_rag1_scores_v3.jsonl",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    args = parser.parse_args()
    condition = args.condition
    plan = json.loads((OUT / f"{condition}_plan.json").read_text(encoding="utf-8"))
    plan_rows = {row["id"]: row for row in plan["requests"]}
    predictions_path = OUT / f"qwen_{condition}.jsonl"
    prediction_list = read_jsonl(predictions_path)
    predictions = {row["id"]: row for row in prediction_list}
    manifest_rows = read_jsonl(DATA / "private_manifest.jsonl")
    manifest = {row["id"]: row for row in manifest_rows}
    family_meta = {row["template_family_id"]: row for row in manifest_rows}
    assert len(prediction_list) == len(predictions) == len(plan_rows) == len(manifest) == 240
    assert set(predictions) == set(plan_rows) == set(manifest)
    assert all(predictions[ident]["request_hash"] == plan_rows[ident]["request_hash"]
               for ident in predictions)
    master_meta = {row["id"]: row for row in read_jsonl(MASTER / "manifest.jsonl")}
    master_inputs = {row["id"]: row for row in read_jsonl(MASTER / "inputs.jsonl")}
    audit = {
        "cases": len(plan_rows),
        "retrieval_split_only": all(master_meta[row["demonstration_id"]]["planned_split"] == "retrieval"
                                    for row in plan_rows.values()),
        "same_level_rate": sum(master_meta[row["demonstration_id"]]["ladder_level"] ==
                               manifest[row["id"]]["ladder_level"] for row in plan_rows.values()) / 240,
        "same_type_rate": sum(master_meta[row["demonstration_id"]]["chart_type"] ==
                              manifest[row["id"]]["chart_type"] for row in plan_rows.values()) / 240,
        "family_overlap_count": sum(master_meta[row["demonstration_id"]]["template_family_id"] ==
                                    manifest[row["id"]]["template_family_id"] for row in plan_rows.values()),
        "identical_table_count": sum(master_inputs[row["demonstration_id"]]["table_data"] ==
                                     master_inputs[row["id"]]["table_data"] for row in plan_rows.values()),
        "cosine_min": min(row["cosine"] for row in plan_rows.values()),
        "cosine_mean": sum(row["cosine"] for row in plan_rows.values()) / 240,
        "cosine_max": max(row["cosine"] for row in plan_rows.values()),
        "cosine_ge_0_98": sum(row["cosine"] >= 0.98 for row in plan_rows.values()),
        "unique_demonstrations": len({row["demonstration_id"] for row in plan_rows.values()}),
        "minimum_eligible_demonstrations": min(row["eligible_count"] for row in plan_rows.values()),
    }
    assert audit["retrieval_split_only"] and audit["same_level_rate"] == 1.0
    assert audit["family_overlap_count"] == audit["identical_table_count"] == audit["cosine_ge_0_98"] == 0
    assert audit["same_type_rate"] == (1.0 if condition == "same_type_level_unranked_pd" else 0.0)
    scores_path = OUT / f"qwen_{condition}_scores_v3.jsonl"
    evaluate_files(predictions_path, DATA / "private_references.jsonl",
                   DATA / "private_eval_contracts_v3.jsonl", scores_path)
    scores = {row["id"]: row for row in read_jsonl(scores_path)}
    assert set(scores) == set(manifest)
    comparisons = {name: {row["id"]: row for row in read_jsonl(path)}
                   for name, path in COMPARISONS.items()}
    assert all(set(rows) == set(scores) for rows in comparisons.values())
    overall = {metric: sum(float(row[metric]) for row in scores.values()) / 240 for metric in METRICS}
    slopes = family_slopes(scores, manifest)
    by_level = {f"L{level}": {"n": 48, **{
        metric: sum(float(scores[ident][metric]) for ident, meta in manifest.items()
                    if meta["ladder_level"] == level) / 48 for metric in METRICS}}
        for level in range(5)}
    paired = {}
    for name, baseline in comparisons.items():
        delta = {ident: float(scores[ident]["ECF"]) - float(baseline[ident]["ECF"])
                 for ident in scores}
        paired[name] = {
            "mean_ecf_delta": sum(delta.values()) / 240,
            "family_clustered_stratified_95ci": bootstrap_family(delta, manifest),
        }
    successful = [row for row in predictions.values() if row["status"] == "ok"]
    prompt_tokens = [row["response"]["usage"]["prompt_tokens"] for row in successful
                     if isinstance(row.get("response", {}).get("usage", {}).get("prompt_tokens"), int)]
    report = {
        "protocol": "post_review_supplemental_v1", "condition": condition,
        "model": "Qwen3-4B-Q4_K_M", "cases": 240, "families": 48,
        "selection_audit": audit,
        "output_status": dict(Counter(row["status"] for row in predictions.values())),
        "error_counts": dict(Counter(row.get("error") for row in predictions.values()
                                     if row["status"] != "ok")),
        "mean_prompt_tokens_successful": sum(prompt_tokens) / len(prompt_tokens) if prompt_tokens else None,
        "overall": overall, "by_level": by_level,
        "mean_within_family_ecf_slope": sum(slopes.values()) / len(slopes),
        "slope_family_clustered_stratified_95ci": bootstrap_slopes(slopes, family_meta),
        "paired_comparisons": paired,
    }
    report_path = OUT / f"{condition}_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"condition": condition, "ECF": overall["ECF"],
                      "slope": report["mean_within_family_ecf_slope"],
                      "delta_vs_pd_rag1": paired["pd_rag1"],
                      "status": report["output_status"], "report": str(report_path)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
