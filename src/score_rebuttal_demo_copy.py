"""Score literal copying of selected retrieval examples on held-out targets."""
from __future__ import annotations

import json
from pathlib import Path

from evaluate_complex_echarts_v3 import evaluate_files
from summarize_ladder_interventions import bootstrap_family


ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data/echarts_complexity_ladders_v2"
TARGET = ROOT / "data/complex_echarts_ladder_replication_v2"
OUT = ROOT / "results/rebuttal_controls_v1"
CONDITION = "same_type_level_unranked_pd"
METRICS = ("ExecRate", "CoreStructF1", "DataF1", "ComponentSat", "ECF", "AllConstraintPass")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    plan = json.loads((OUT / f"{CONDITION}_plan.json").read_text(encoding="utf-8"))
    inputs = {row["id"]: row for row in read_jsonl(MASTER / "inputs.jsonl")}
    meta = {row["id"]: row for row in read_jsonl(MASTER / "manifest.jsonl")}
    refs = {row["id"]: row for row in read_jsonl(MASTER / "references.jsonl")}
    manifest = {row["id"]: row for row in read_jsonl(TARGET / "private_manifest.jsonl")}
    assert len(plan["requests"]) == len(manifest) == 240
    output = []
    for row in plan["requests"]:
        ident, demo = row["id"], row["demonstration_id"]
        assert meta[demo]["planned_split"] == "retrieval"
        assert meta[demo]["template_family_id"] != manifest[ident]["template_family_id"]
        assert inputs[demo]["table_data"] != inputs[ident]["table_data"]
        output.append({"id": ident, "status": "ok", "echarts_option": refs[demo]["echarts_option"],
                       "source_demonstration_id": demo,
                       "condition": "literal_demo_option_copy_not_model_output"})
    predictions_path = OUT / "literal_demo_copy.jsonl"
    predictions_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output),
                                encoding="utf-8")
    scores_path = OUT / "literal_demo_copy_scores_v3.jsonl"
    evaluate_files(predictions_path, TARGET / "private_references.jsonl",
                   TARGET / "private_eval_contracts_v3.jsonl", scores_path)
    scores = {row["id"]: row for row in read_jsonl(scores_path)}
    model = {row["id"]: row for row in read_jsonl(OUT / f"qwen_{CONDITION}_scores_v3.jsonl")}
    model_predictions = {row["id"]: row for row in read_jsonl(OUT / f"qwen_{CONDITION}.jsonl")}
    assert set(scores) == set(model) == set(manifest)
    assert set(model_predictions) == set(manifest)
    report = {
        "design": "literal selected retrieval option pasted as the held-out prediction; no model call",
        "cases": 240, "different_tables": 240, "family_overlap": 0,
        "generated_exact_demonstration_option_matches": sum(
            model_predictions[row["id"]].get("echarts_option") ==
            refs[row["demonstration_id"]]["echarts_option"]
            for row in plan["requests"]),
        "generated_exact_target_reference_option_matches": sum(
            model_predictions[ident].get("echarts_option") == refs[ident]["echarts_option"]
            for ident in manifest),
        "copy_means": {metric: sum(float(row[metric]) for row in scores.values()) / 240 for metric in METRICS},
        "model_means": {metric: sum(float(row[metric]) for row in model.values()) / 240 for metric in METRICS},
        "paired_model_minus_copy": {}
    }
    for metric in METRICS:
        deltas = {ident: float(model[ident][metric]) - float(scores[ident][metric]) for ident in scores}
        report["paired_model_minus_copy"][metric] = {
            "mean": sum(deltas.values()) / 240,
            "family_clustered_stratified_95ci": bootstrap_family(deltas, manifest),
        }
    report_path = OUT / "literal_demo_copy_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"copy_ecf": report["copy_means"]["ECF"],
                      "copy_data_f1": report["copy_means"]["DataF1"],
                      "model_ecf": report["model_means"]["ECF"],
                      "model_minus_copy_ecf": report["paired_model_minus_copy"]["ECF"],
                      "report": str(report_path)}))


if __name__ == "__main__":
    main()
