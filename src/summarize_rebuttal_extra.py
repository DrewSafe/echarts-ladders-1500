"""Score and summarize three post-review controls without changing paper reports."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from build_rebuttal_single_requirements import satisfied
from check_rebuttal_single_requirements import semantically_satisfied
from evaluate_complex_echarts_v3 import evaluate_files
from summarize_ladder_interventions import bootstrap_family, bootstrap_slopes, family_slopes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/rebuttal_extra_v1"
REPLICATION = ROOT / "data/complex_echarts_ladder_replication_v2"
SINGLE = ROOT / "data/rebuttal_single_requirements_v2"
DIRECT = ROOT / "results/complex_echarts_ladder_replication_v2/QWEN3_4B_DIRECT_ZERO_SHOT_REPLICATION_scores_v3.jsonl"
UNRANKED = ROOT / "results/rebuttal_controls_v1/qwen_same_type_level_unranked_pd_scores_v3.jsonl"
METRICS = ("ExecRate", "CoreStructF1", "DataF1", "ComponentSat", "ECF", "AllConstraintPass")


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def mapped(path: Path) -> dict[str, dict]:
    rows = read(path)
    result = {row["id"]: row for row in rows}
    if len(rows) != len(result):
        raise ValueError(f"Duplicate IDs in {path}")
    return result


def mean(rows: dict[str, dict], metric: str) -> float:
    return sum(float(row[metric]) for row in rows.values()) / len(rows)


def type_macro(values: dict[str, float], manifest: dict[str, dict]) -> float:
    grouped: dict[str, list[float]] = defaultdict(list)
    for ident, value in values.items():
        grouped[manifest[ident]["chart_type"]].append(float(value))
    return sum(sum(group) / len(group) for group in grouped.values()) / len(grouped)


def metric_macro(rows: dict[str, dict], manifest: dict[str, dict], metric: str) -> float:
    return type_macro({ident: float(row[metric]) for ident, row in rows.items()}, manifest)


def paired_delta(a: dict[str, dict], b: dict[str, dict], manifest: dict[str, dict], metric: str = "ECF") -> dict:
    if set(a) != set(b) or set(a) != set(manifest):
        raise ValueError("Paired IDs differ")
    values = {ident: float(a[ident][metric]) - float(b[ident][metric]) for ident in a}
    return {"type_macro_mean": type_macro(values, manifest),
            "case_mean": sum(values.values()) / len(values),
            "family_stratified_ci95": bootstrap_family(values, manifest)}


def summarize_highcap() -> dict:
    plan = json.loads((OUT / "highcap_plan.json").read_text(encoding="utf-8"))
    predictions = mapped(OUT / "qwen_direct_8192.jsonl")
    planned = {r["id"]: r for r in plan["requests"]}
    manifest = mapped(REPLICATION / "private_manifest.jsonl")
    if len(predictions) != len(planned) != len(manifest) or set(predictions) != set(planned) or set(predictions) != set(manifest):
        raise ValueError("High-cap run must cover 240 exact frozen cases")
    if any(row.get("response", {}).get("request_hash") != planned[ident]["request_hash"]
           for ident, row in predictions.items() if row.get("status") == "ok"):
        raise ValueError("High-cap request hash mismatch")
    scores_path = OUT / "qwen_direct_8192_scores_v3.jsonl"
    evaluate_files(OUT / "qwen_direct_8192.jsonl", REPLICATION / "private_references.jsonl",
                   REPLICATION / "private_eval_contracts_v3.jsonl", scores_path)
    scores, direct = mapped(scores_path), mapped(DIRECT)
    matched_predictions = mapped(OUT / "qwen_direct_4096_matched_context.jsonl")
    matched_plan = json.loads((OUT / "matched_context_4096_plan.json").read_text(encoding="utf-8"))
    matched_hashes = {row["id"]: row["request_hash"] for row in matched_plan["requests"]}
    if set(matched_predictions) != set(matched_hashes) or any(
            row.get("request_hash") != matched_hashes[ident] for ident, row in matched_predictions.items()):
        raise ValueError("Matched-context 4096 output does not match frozen plan")
    if any(row.get("response", {}).get("cache_hit") is not False
           for row in matched_predictions.values() if row.get("status") == "ok"):
        raise ValueError("Matched-context 4096 control reused a prior cache response")
    matched_scores_path = OUT / "qwen_direct_4096_matched_context_scores_v3.jsonl"
    evaluate_files(OUT / "qwen_direct_4096_matched_context.jsonl", REPLICATION / "private_references.jsonl",
                   REPLICATION / "private_eval_contracts_v3.jsonl", matched_scores_path)
    matched = mapped(matched_scores_path)
    if set(scores) != set(direct) or set(scores) != set(matched):
        raise ValueError("Original and high-cap IDs differ")
    slopes = family_slopes(scores, manifest)
    direct_slopes = family_slopes(direct, manifest)
    matched_slopes = family_slopes(matched, manifest)
    family_meta = {meta["template_family_id"]: meta for meta in manifest.values()}
    slope_delta = {family: slopes[family] - direct_slopes[family] for family in slopes}
    matched_slope_delta = {family: slopes[family] - matched_slopes[family] for family in slopes}
    slope_manifest = {family: {"template_family_id": family, "chart_type": family_meta[family]["chart_type"]}
                      for family in slope_delta}
    by_level = {}
    for level in range(5):
        ids = [ident for ident, meta in manifest.items() if int(meta["ladder_level"]) == level]
        selected = {ident: scores[ident] for ident in ids}
        original = {ident: direct[ident] for ident in ids}
        same_context = {ident: matched[ident] for ident in ids}
        selected_meta = {ident: manifest[ident] for ident in ids}
        by_level[f"L{level}"] = {"n": len(ids), "highcap_ecf": mean(selected, "ECF"),
                                "original_ecf": mean(original, "ECF"),
                                "ecf_delta": paired_delta(selected, original, selected_meta),
                                "matched_4096_ecf": mean(same_context, "ECF"),
                                "highcap_minus_matched_4096": paired_delta(selected, same_context, selected_meta),
                                "highcap_exec": mean(selected, "ExecRate"),
                                "original_exec": mean(original, "ExecRate"),
                                "matched_4096_exec": mean(same_context, "ExecRate")}
    original_preds = mapped(ROOT / "results/complex_echarts_ladder_test_v2/QWEN3_4B_DIRECT_ZERO_SHOT.jsonl")
    original_length = {ident for ident in scores if "length" in str(original_preds[ident].get("error", "")).lower()}
    highcap_length = {ident for ident, row in predictions.items() if "length" in str(row.get("error", "")).lower()}
    matched_length = {ident for ident, row in matched_predictions.items() if "length" in str(row.get("error", "")).lower()}
    report = {"status": "post_review_supplemental", "condition": "direct_qwen_8192",
              "cases": 240, "families": 48, "source_plan": str((OUT / "highcap_plan.json").relative_to(ROOT)),
              "original_cap": 4096, "supplemental_cap": 8192,
              "output_status": dict(Counter(row["status"] for row in predictions.values())),
              "error_counts": dict(Counter(row.get("error", "") for row in predictions.values() if row["status"] != "ok")),
              "original_length_errors_on_240": len(original_length),
              "highcap_length_errors_on_240": len(highcap_length),
              "original_length_errors_rescued": len(original_length - highcap_length),
              "matched_4096_length_errors_on_240": len(matched_length),
              "matched_4096_length_errors_rescued_by_8192": len(matched_length - highcap_length),
              "overall": {"highcap": {m: mean(scores, m) for m in METRICS},
                          "original": {m: mean(direct, m) for m in METRICS},
                          "matched_4096": {m: mean(matched, m) for m in METRICS},
                          "paired_ecf_delta": paired_delta(scores, direct, manifest),
                          "highcap_minus_matched_4096": paired_delta(scores, matched, manifest),
                          "matched_4096_minus_original": paired_delta(matched, direct, manifest)},
              "by_level": by_level,
              "within_family_slope": {"highcap": sum(slopes.values()) / len(slopes),
                                      "original": sum(direct_slopes.values()) / len(direct_slopes),
                                      "paired_delta": sum(slope_delta.values()) / len(slope_delta),
                                      "paired_delta_ci95": bootstrap_family(slope_delta, slope_manifest),
                                      "matched_4096": sum(matched_slopes.values()) / len(matched_slopes),
                                      "highcap_minus_matched_4096": sum(matched_slope_delta.values()) / len(matched_slope_delta),
                                      "highcap_minus_matched_4096_ci95": bootstrap_family(matched_slope_delta, slope_manifest),
                                      "highcap_ci95": bootstrap_slopes(slopes, family_meta)}}
    path = OUT / "highcap_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def summarize_length() -> dict:
    plan = json.loads((OUT / "neutral_length_matched_v2_plan.json").read_text(encoding="utf-8"))
    planned = {r["id"]: r for r in plan["requests"]}
    predictions = mapped(OUT / "qwen_neutral_length_matched_v2.jsonl")
    manifest = mapped(REPLICATION / "private_manifest.jsonl")
    if len(predictions) != len(planned) != len(manifest) or set(predictions) != set(planned) or set(predictions) != set(manifest):
        raise ValueError("Length control must cover 240 exact frozen cases")
    if any(predictions[ident].get("request_hash") != planned[ident]["request_hash"] for ident in planned):
        raise ValueError("Length control request hash mismatch")
    if any(row.get("response", {}).get("request_hash") != planned[ident]["request_hash"]
           for ident, row in predictions.items() if row.get("status") == "ok"):
        raise ValueError("Length control provider response hash mismatch")
    if any(row["original_user_tokens"] != row["neutral_user_tokens"] or
           row["original_assistant_tokens"] != row["neutral_assistant_tokens"] for row in planned.values()):
        raise ValueError("Length control token mismatch")
    scores_path = OUT / "qwen_neutral_length_matched_v2_scores_v3.jsonl"
    evaluate_files(OUT / "qwen_neutral_length_matched_v2.jsonl", REPLICATION / "private_references.jsonl",
                   REPLICATION / "private_eval_contracts_v3.jsonl", scores_path)
    scores, direct, unranked = mapped(scores_path), mapped(DIRECT), mapped(UNRANKED)
    example_predictions = mapped(ROOT / "results/rebuttal_controls_v1/qwen_same_type_level_unranked_pd.jsonl")
    if set(scores) != set(direct) or set(scores) != set(unranked):
        raise ValueError("Length control comparison IDs differ")
    usage_deltas = []
    for ident, row in predictions.items():
        neutral_usage = row.get("response", {}).get("usage", {})
        example_usage = example_predictions[ident].get("response", {}).get("usage", {})
        if isinstance(neutral_usage, dict) and isinstance(example_usage, dict):
            neutral_tokens, example_tokens = neutral_usage.get("prompt_tokens"), example_usage.get("prompt_tokens")
            if isinstance(neutral_tokens, int) and isinstance(example_tokens, int):
                usage_deltas.append(neutral_tokens - example_tokens)
    report = {"status": "post_review_supplemental", "condition": "neutral_length_matched_v2",
              "cases": 240, "families": 48, "role_structure_matched": True,
              "exact_raw_token_match_per_demo_message": True,
              "total_original_demonstration_tokens": sum(row["original_user_tokens"] + row["original_assistant_tokens"] for row in planned.values()),
              "provider_prompt_token_check": {"common_successful_cases": len(usage_deltas),
                                              "mean_delta_neutral_minus_example": sum(usage_deltas) / len(usage_deltas) if usage_deltas else None,
                                              "max_absolute_delta": max(map(abs, usage_deltas)) if usage_deltas else None,
                                              "exact_match_count": sum(delta == 0 for delta in usage_deltas)},
              "output_status": dict(Counter(row["status"] for row in predictions.values())),
              "error_counts": dict(Counter(row.get("error", "") for row in predictions.values() if row["status"] != "ok")),
              "overall": {"neutral": {m: mean(scores, m) for m in METRICS},
                          "direct": {m: mean(direct, m) for m in METRICS},
                          "same_type_level_example": {m: mean(unranked, m) for m in METRICS},
                          "neutral_minus_direct": paired_delta(scores, direct, manifest),
                          "example_minus_neutral": paired_delta(unranked, scores, manifest)},
              "by_level": {f"L{level}": {"neutral_ecf": mean({i: scores[i] for i, m in manifest.items() if m["ladder_level"] == level}, "ECF"),
                                           "example_ecf": mean({i: unranked[i] for i, m in manifest.items() if m["ladder_level"] == level}, "ECF")}
                           for level in range(5)}}
    path = OUT / "neutral_length_matched_v2_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def summarize_single() -> dict:
    freeze = json.loads((SINGLE / "freeze.json").read_text(encoding="utf-8"))
    plan = json.loads((OUT / "single_request_plan_v2.json").read_text(encoding="utf-8"))
    planned = {row["id"]: row["request_hash"] for row in plan["requests"]}
    manifest = mapped(SINGLE / "private_manifest.jsonl")
    predictions = mapped(OUT / "qwen_single_requirements_v2.jsonl")
    if len(predictions) != freeze["cases"] or set(predictions) != set(manifest) or set(predictions) != set(planned):
        raise ValueError("Single-requirement probe is incomplete")
    if any(row.get("response", {}).get("request_hash") != planned[ident]
           for ident, row in predictions.items() if row.get("status") == "ok"):
        raise ValueError("Single-requirement request hash mismatch")
    scores_path = OUT / "qwen_single_requirements_v2_scores_v3.jsonl"
    evaluate_files(OUT / "qwen_single_requirements_v2.jsonl", SINGLE / "private_references.jsonl",
                   SINGLE / "private_eval_contracts_v3.jsonl", scores_path)
    scores = mapped(scores_path)
    no_update_scores = mapped(OUT / "single_no_update_scores_v3.jsonl")
    no_update_predictions = mapped(OUT / "single_no_update_predictions.jsonl")
    if set(no_update_scores) != set(scores) or set(no_update_predictions) != set(scores):
        raise ValueError("No-update control IDs differ")
    bases = {meta["base_id"]: ident for ident, meta in manifest.items() if meta["requirement"] == "base"}
    if len(bases) != freeze["base_cases"]:
        raise ValueError("Baseline families incomplete")
    original_validation = mapped(ROOT / "results/complex_echarts_ladder_validation_v2/QWEN3_4B_DIRECT_ZERO_SHOT_scores_v3.jsonl")
    baseline_repro = {base_id: {"probe_ecf": scores[ident]["ECF"],
                                "original_ecf": original_validation[base_id]["ECF"]}
                      for base_id, ident in bases.items()}
    baseline_exact_matches = sum(abs(row["probe_ecf"] - row["original_ecf"]) <= 1e-12
                                 for row in baseline_repro.values())
    grouped: dict[str, list[str]] = defaultdict(list)
    for ident, meta in manifest.items():
        if meta["requirement"] != "base":
            grouped[meta["requirement"]].append(ident)
    requirements = {}
    for kind, ids in grouped.items():
        selected = {ident: scores[ident] for ident in ids}
        paired = {ident: original_validation[manifest[ident]["base_id"]] for ident in ids}
        selected_meta = {ident: manifest[ident] for ident in ids}
        exact = {ident: int(predictions[ident].get("status") == "ok" and
                            satisfied(predictions[ident]["echarts_option"], kind)) for ident in ids}
        semantic = {ident: int(predictions[ident].get("status") == "ok" and
                               semantically_satisfied(predictions[ident]["echarts_option"], kind)) for ident in ids}
        no_update_exact = {ident: int(no_update_predictions[ident].get("status") == "ok" and
                                      satisfied(no_update_predictions[ident]["echarts_option"], kind)) for ident in ids}
        no_update_semantic = {ident: int(no_update_predictions[ident].get("status") == "ok" and
                                         semantically_satisfied(no_update_predictions[ident]["echarts_option"], kind)) for ident in ids}
        renderable_exact = {ident: int(exact[ident] and scores[ident]["ExecRate"] == 1) for ident in ids}
        no_update = {ident: no_update_scores[ident] for ident in ids}
        requirements[kind] = {"n": len(ids), "chart_types": len({manifest[i]["chart_type"] for i in ids}),
                              "v3_contract_adds_token_rate": sum(bool(manifest[i]["new_v3_contract_tokens"]) for i in ids) / len(ids),
                              "exact_option_success": type_macro(exact, selected_meta),
                              "semantic_equivalence_success": type_macro(semantic, selected_meta),
                              "semantic_equivalence_ci95": bootstrap_family(semantic, selected_meta),
                              "representation_only_mismatches": sum(semantic[i] and not exact[i] for i in ids),
                              "no_update_exact_success": type_macro(no_update_exact, selected_meta),
                              "no_update_semantic_success": type_macro(no_update_semantic, selected_meta),
                              "exact_option_ci95": bootstrap_family(exact, selected_meta),
                              "renderable_exact_success": type_macro(renderable_exact, selected_meta),
                              "mean_ecf": metric_macro(selected, selected_meta, "ECF"),
                              "paired_base_ecf": metric_macro(paired, selected_meta, "ECF"),
                              "paired_ecf_delta": paired_delta(selected, paired, selected_meta),
                              "no_update_ecf": metric_macro(no_update, selected_meta, "ECF"),
                              "paired_ecf_gain_over_no_update": paired_delta(selected, no_update, selected_meta),
                              "exec_rate": metric_macro(selected, selected_meta, "ExecRate"),
                              "model_errors": sum(predictions[i]["status"] != "ok" for i in ids)}
    report = {"status": "post_review_supplemental_validation_only", "condition": "single_requirement",
              "cases": len(predictions), "base_cases": len(bases), "requirements": requirements,
              "baseline_reproduced_exactly": baseline_exact_matches == len(bases),
              "baseline_exact_match_count": baseline_exact_matches,
              "output_status": dict(Counter(row["status"] for row in predictions.values())),
              "source_freeze": str((SINGLE / "freeze.json").relative_to(ROOT)),
              "method": "Each variant adds one obligation to the same validation L0 family; exact per-obligation checker supplements frozen v3 ECF."}
    path = OUT / "single_requirement_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=("highcap", "length", "single"), required=True)
    args = parser.parse_args()
    report = {"highcap": summarize_highcap, "length": summarize_length,
              "single": summarize_single}[args.condition]()
    print(json.dumps({"condition": report["condition"], "cases": report["cases"],
                      "output_status": report["output_status"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
