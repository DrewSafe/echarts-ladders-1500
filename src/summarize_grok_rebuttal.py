"""Score a complete budgeted Grok 4.6 post-review replication."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from evaluate_complex_echarts_v3 import evaluate_files
from summarize_ladder_interventions import bootstrap_family, bootstrap_slopes, family_slopes


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/complex_echarts_ladder_replication_v2"
OUT = ROOT / "results/rebuttal_grok46_v1"
PREDICTIONS = OUT / "grok46_240_final.jsonl"
METRICS = ("ExecRate", "CoreStructF1", "DataF1", "ComponentSat", "ECF", "AllConstraintPass")
BASELINES = {
    "qwen_direct": ROOT / "results/complex_echarts_ladder_replication_v2/QWEN3_4B_DIRECT_ZERO_SHOT_REPLICATION_scores_v3.jsonl",
    "llama_direct": ROOT / "results/complex_echarts_ladder_replication_v2/LLAMA31_8B_DIRECT_ZERO_SHOT_REPLICATION_scores_v3.jsonl",
    "mistral_direct": ROOT / "results/complex_echarts_ladder_replication_v2/MISTRAL7B_DIRECT_ZERO_SHOT_REPLICATION_scores_v3.jsonl",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    prediction_list = read_jsonl(PREDICTIONS)
    predictions = {row["id"]: row for row in prediction_list}
    manifest_rows = read_jsonl(DATA / "private_manifest.jsonl")
    manifest = {row["id"]: row for row in manifest_rows}
    family_meta = {row["template_family_id"]: row for row in manifest_rows}
    if len(prediction_list) != len(predictions) or set(predictions) != set(manifest):
        raise ValueError(f"Incomplete or duplicate Grok run: {len(prediction_list)}/240")
    scores_path = OUT / "grok46_240_scores_v3.jsonl"
    evaluate_files(PREDICTIONS, DATA / "private_references.jsonl",
                   DATA / "private_eval_contracts_v3.jsonl", scores_path)
    scores = {row["id"]: row for row in read_jsonl(scores_path)}
    assert set(scores) == set(manifest)
    slopes = family_slopes(scores, manifest)
    by_level = {f"L{level}": {"n": 48, **{
        metric: sum(float(scores[ident][metric]) for ident, meta in manifest.items()
                    if meta["ladder_level"] == level) / 48 for metric in METRICS}}
        for level in range(5)}
    by_type = {chart_type: sum(float(scores[ident]["ECF"]) for ident, meta in manifest.items()
                               if meta["chart_type"] == chart_type) / 20
               for chart_type in sorted({row["chart_type"] for row in manifest.values()})}
    paired = {}
    for name, path in BASELINES.items():
        baseline = {row["id"]: row for row in read_jsonl(path)}
        assert set(baseline) == set(scores)
        delta = {ident: float(scores[ident]["ECF"]) - float(baseline[ident]["ECF"])
                 for ident in scores}
        paired[name] = {"mean_ecf_delta": sum(delta.values()) / 240,
                        "family_clustered_stratified_95ci": bootstrap_family(delta, manifest)}
    successful = [row for row in predictions.values() if row["status"] == "ok"]
    usages = [row["response"].get("usage", {}) for row in successful]
    recovery_attempts = read_jsonl(OUT / "grok46_recovery_attempts.jsonl")
    first_retry_audit = json.loads((OUT / "transport_retry_audit.json").read_text(encoding="utf-8"))
    v1_rows = read_jsonl(OUT / "grok46_240.jsonl")
    total_charge = (sum(float(row["budget_charge_usd"]) for row in v1_rows)
                    + float(first_retry_audit["first_attempt_budget_charge_usd"])
                    + sum(float(row["budget_charge_usd"]) for row in recovery_attempts))
    report = {
        "protocol": "post_review_grok46_replication_v1", "model": "grok-4.6",
        "cases": 240, "families": 48, "score_set": "original_frozen_replication_240",
        "output_status": dict(Counter(row["status"] for row in predictions.values())),
        "error_counts": dict(Counter(row.get("error") for row in predictions.values()
                                     if row["status"] != "ok")),
        "conservative_usd_charge": total_charge,
        "recoveries": {"pre_recovery_transport_failures": 2,
                       "logged_recovery_attempts": len(recovery_attempts),
                       "recovery_transport_failures": sum(
                           str(row.get("error", "")).startswith("Provider transport/JSON failure:")
                           for row in recovery_attempts)},
        "reported_prompt_tokens": sum(int(row.get("prompt_tokens", 0)) for row in usages),
        "reported_completion_tokens": sum(int(row.get("completion_tokens", 0)) for row in usages),
        "overall": {metric: sum(float(row[metric]) for row in scores.values()) / 240 for metric in METRICS},
        "by_level": by_level, "by_type_ecf": by_type,
        "mean_within_family_ecf_slope": sum(slopes.values()) / len(slopes),
        "slope_family_clustered_stratified_95ci": bootstrap_slopes(slopes, family_meta),
        "paired_comparisons": paired,
    }
    report_path = OUT / "grok46_240_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ECF": report["overall"]["ECF"],
                      "slope": report["mean_within_family_ecf_slope"],
                      "status": report["output_status"],
                      "charge_usd": report["conservative_usd_charge"],
                      "delta_vs_qwen": paired["qwen_direct"],
                      "report": str(report_path)}))


if __name__ == "__main__":
    main()
