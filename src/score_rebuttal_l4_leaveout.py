"""Score the frozen validation L4 leave-one-bundle-out control."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from evaluate_complex_echarts_v3 import evaluate_files
from summarize_rebuttal_extra import mapped, mean, paired_delta

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rebuttal_l4_leaveout_v1"
OUT = ROOT / "results/rebuttal_extra_v1"


def main() -> None:
    freeze = json.loads((DATA / "freeze.json").read_text(encoding="utf-8"))
    plan = json.loads((OUT / "l4_leaveout_plan.json").read_text(encoding="utf-8"))
    predictions = mapped(OUT / "qwen_l4_leaveout_v1.jsonl")
    manifest = mapped(DATA / "private_manifest.jsonl")
    planned = {row["id"]: row["request_hash"] for row in plan["requests"]}
    if len(predictions) != freeze["cases"] or set(predictions) != set(manifest) or set(predictions) != set(planned):
        raise ValueError("Leaveout model results must cover all frozen 120 IDs")
    if any(row.get("response", {}).get("request_hash") != planned[ident]
           for ident, row in predictions.items() if row.get("status") == "ok"):
        raise ValueError("Leaveout request hash mismatch")
    if any(row.get("response", {}).get("cache_hit") is not False
           for row in predictions.values() if row.get("status") == "ok"):
        raise ValueError("Leaveout results reused a prior response cache")
    full_by_family = {meta["template_family_id"]: ident for ident, meta in manifest.items()
                      if meta["condition"] == "full"}
    if len(full_by_family) != freeze["families"]:
        raise ValueError("Missing full L4 controls")
    no_update = []
    for ident, meta in manifest.items():
        source = predictions[full_by_family[meta["template_family_id"]]]
        row = {"id": ident, "status": source["status"]}
        if source["status"] == "ok":
            row["echarts_option"] = source["echarts_option"]
        else:
            row["error"] = source.get("error", "")
        no_update.append(row)
    no_update_path = OUT / "l4_leaveout_no_update_predictions.jsonl"
    no_update_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in no_update),
                              encoding="utf-8")
    scores_path = OUT / "qwen_l4_leaveout_v1_scores_v3.jsonl"
    no_update_scores_path = OUT / "l4_leaveout_no_update_scores_v3.jsonl"
    evaluate_files(OUT / "qwen_l4_leaveout_v1.jsonl", DATA / "private_references.jsonl",
                   DATA / "private_eval_contracts_v3.jsonl", scores_path)
    evaluate_files(no_update_path, DATA / "private_references.jsonl",
                   DATA / "private_eval_contracts_v3.jsonl", no_update_scores_path)
    scores, no_update_scores = mapped(scores_path), mapped(no_update_scores_path)
    if set(scores) != set(manifest) or set(no_update_scores) != set(manifest):
        raise ValueError("Leaveout score IDs differ")
    groups = {}
    for condition in freeze["conditions"]:
        selected_ids = [ident for ident, meta in manifest.items() if meta["condition"] == condition]
        if len(selected_ids) != freeze["families"]:
            raise ValueError(f"Incomplete {condition} group")
        selected_meta = {ident: manifest[ident] for ident in selected_ids}
        selected = {ident: scores[ident] for ident in selected_ids}
        unchanged = {ident: no_update_scores[ident] for ident in selected_ids}
        full = {ident: scores[full_by_family[manifest[ident]["template_family_id"]]]
                for ident in selected_ids}
        groups[condition] = {
            "n": len(selected_ids),
            "removed_assessed_tokens": sum(len(manifest[i]["removed_assessed_tokens"]) for i in selected_ids),
            "output_status": dict(Counter(predictions[i]["status"] for i in selected_ids)),
            "ecf": mean(selected, "ECF"),
            "exec_rate": mean(selected, "ExecRate"),
            "fresh_full_ecf": mean(full, "ECF"),
            "unchanged_full_option_rescored_ecf": mean(unchanged, "ECF"),
            "generated_minus_fresh_full": paired_delta(selected, full, selected_meta),
            "generated_minus_unchanged_option": paired_delta(selected, unchanged, selected_meta),
        }
    report = {"status": "post_review_supplemental_validation_only", "condition": "l4_leaveout",
              "cases": len(predictions), "families": freeze["families"],
              "output_status": dict(Counter(row["status"] for row in predictions.values())),
              "groups": groups,
              "method": "Remove one of four cumulative L1-L4 requirement bundles from each validation L4 query; compare regenerated output with fresh full-L4 output and the same full output rescored against the reduced contract.",
              "source_freeze": str((DATA / "freeze.json").relative_to(ROOT))}
    (OUT / "l4_leaveout_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
    print(json.dumps({"cases": report["cases"], "output_status": report["output_status"]}))


if __name__ == "__main__":
    main()
