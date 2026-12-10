"""Score and summarize frozen Qwen strategy interventions."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from evaluate_complex_echarts_v3 import evaluate_files


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/complex_echarts_ladder_replication_v2"
RESULTS = ROOT / "results/complex_echarts_ladder_interventions_v1"
REPORTS = ROOT / "reports/complex_echarts_ladder_interventions_v1"
TEX = ROOT / "paper/icassp2027/generated_intervention_results.tex"
DIRECT = ROOT / "results/complex_echarts_ladder_replication_v2/QWEN3_4B_DIRECT_ZERO_SHOT_REPLICATION_scores_v3.jsonl"
CONDITIONS = {
    "Rag": "rag1",
    "PatternRag": "rag1_pattern_disjoint",
    "TypeShot": "type_shot1",
    "Refine": "self_refine1",
}
METRICS = ("ExecRate", "CoreStructF1", "DataF1", "ComponentSat", "ECF", "AllConstraintPass")
TEX_METRIC = {"ExecRate": "ExecRate", "CoreStructF1": "CoreStructFOne", "DataF1": "DataFOne",
              "ComponentSat": "ComponentSat", "ECF": "ECF", "AllConstraintPass": "AllConstraintPass"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def percentile(draws: list[float]) -> list[float]:
    draws.sort()
    return [draws[int(.025 * len(draws))], draws[int(.975 * len(draws))]]


def bootstrap_family(values: dict[str, float], manifest: dict[str, dict], draws: int = 4000) -> list[float]:
    family_values: dict[str, list[float]] = defaultdict(list)
    family_type = {}
    for ident, value in values.items():
        meta = manifest[ident]
        family_values[meta["template_family_id"]].append(value)
        family_type[meta["template_family_id"]] = meta["chart_type"]
    by_type: dict[str, list[str]] = defaultdict(list)
    for family, chart_type in family_type.items():
        by_type[chart_type].append(family)
    rng = random.Random(20260914)
    estimates = []
    for _ in range(draws):
        type_means = []
        for chart_type in sorted(by_type):
            families = by_type[chart_type]
            sampled = [families[rng.randrange(len(families))] for _ in families]
            type_means.append(sum(sum(family_values[f]) / len(family_values[f]) for f in sampled) / len(sampled))
        estimates.append(sum(type_means) / len(type_means))
    return percentile(estimates)


def family_slopes(rows: dict[str, dict], manifest: dict[str, dict]) -> dict[str, float]:
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for ident, row in rows.items():
        meta = manifest[ident]
        grouped[meta["template_family_id"]].append((int(meta["ladder_level"]), float(row["ECF"])))
    slopes = {}
    for family, points in grouped.items():
        if len(points) != 5:
            raise ValueError("Every intervention family must contain L0--L4")
        mean_x = 2.0
        mean_y = sum(y for _, y in points) / 5
        slopes[family] = sum((x - mean_x) * (y - mean_y) for x, y in points) / 10.0
    return slopes


def bootstrap_slopes(slopes: dict[str, float], family_meta: dict[str, dict], draws: int = 4000) -> list[float]:
    fake_manifest = {family: {"template_family_id": family,
                              "chart_type": family_meta[family]["chart_type"]} for family in slopes}
    return bootstrap_family(slopes, fake_manifest, draws)


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    manifest_rows = read_jsonl(DATA / "private_manifest.jsonl")
    manifest = {row["id"]: row for row in manifest_rows}
    family_meta = {row["template_family_id"]: row for row in manifest_rows}
    direct_rows = {row["id"]: row for row in read_jsonl(DIRECT)}
    if len(direct_rows) != 240:
        raise ValueError("Frozen direct comparison must contain 240 scores")
    master_meta = {row["id"]: row for row in read_jsonl(ROOT / "data/echarts_complexity_ladders_v2/manifest.jsonl")}
    master_inputs = {row["id"]: row for row in read_jsonl(ROOT / "data/echarts_complexity_ladders_v2/inputs.jsonl")}
    retrieval_audit = {}
    for stem in ("rag1", "rag1_pattern_disjoint", "type_shot1"):
        plan = json.loads((RESULTS / f"{stem}_frozen_plan.json").read_text(encoding="utf-8"))
        pairs = [(manifest[item["id"]], master_meta[item["demonstration_id"]],
                  master_inputs[item["id"]], master_inputs[item["demonstration_id"]])
                 for item in plan["requests"]]
        retrieval_audit[stem] = {
            "method": plan["requests"][0]["retrieval_method"],
            "unique_demonstrations": len({item["demonstration_id"] for item in plan["requests"]}),
            "all_demonstrations_from_retrieval_split": all(
                demo["planned_split"] == "retrieval" for _, demo, _, _ in pairs
            ),
            "target_demo_family_overlap": sum(
                target["template_family_id"] == demo["template_family_id"] for target, demo, _, _ in pairs
            ),
            "chart_type_match_rate": sum(target["chart_type"] == demo["chart_type"]
                                         for target, demo, _, _ in pairs) / 240,
            "ladder_level_match_rate": sum(target["ladder_level"] == demo["ladder_level"]
                                           for target, demo, _, _ in pairs) / 240,
            "identical_table_count": sum(target_input["table_data"] == demo_input["table_data"]
                                         for _, _, target_input, demo_input in pairs),
        }
    report = {"design": {"cases": 240, "families": 48, "levels": 5, "draws": 4000,
                         "cluster": "template_family_id", "strata": "chart_type",
                         "comparison": "paired_against_qwen_direct_same_cases"},
              "retrieval_audit": retrieval_audit, "conditions": {}}
    tex = ["% Generated from frozen 240-case Qwen intervention experiments."]
    for prefix, stem in CONDITIONS.items():
        predictions = RESULTS / f"qwen_{stem}.jsonl"
        if len(read_jsonl(predictions)) != 240:
            raise ValueError(f"{stem} is incomplete")
        scores_path = RESULTS / f"qwen_{stem}_scores_v3.jsonl"
        evaluate_files(predictions, DATA / "private_references.jsonl",
                       DATA / "private_eval_contracts_v3.jsonl", scores_path)
        rows = {row["id"]: row for row in read_jsonl(scores_path)}
        overall = {metric: sum(float(row[metric]) for row in rows.values()) / len(rows) for metric in METRICS}
        deltas = {ident: float(rows[ident]["ECF"]) - float(direct_rows[ident]["ECF"]) for ident in rows}
        slopes = family_slopes(rows, manifest)
        levels = {}
        for level in range(5):
            selected = {ident: float(rows[ident]["ECF"]) for ident, meta in manifest.items()
                        if int(meta["ladder_level"]) == level}
            levels[str(level)] = {"mean": sum(selected.values()) / len(selected),
                                  "family_clustered_stratified_95ci": bootstrap_family(selected, manifest)}
        summary = {"overall": overall,
                   "paired_ecf_delta_vs_direct": sum(deltas.values()) / len(deltas),
                   "paired_ecf_delta_family_clustered_stratified_95ci": bootstrap_family(deltas, manifest),
                   "mean_within_family_slope": sum(slopes.values()) / len(slopes),
                   "slope_family_clustered_stratified_95ci": bootstrap_slopes(slopes, family_meta),
                   "by_ladder_level_ecf": levels}
        report["conditions"][stem] = summary
        for metric in METRICS:
            tex.append(f"\\newcommand{{\\testQwen{prefix}{TEX_METRIC[metric]}}}{{{overall[metric]:.3f}}}")
        tex.append(f"\\newcommand{{\\testQwen{prefix}Delta}}{{{summary['paired_ecf_delta_vs_direct']:+.3f}}}")
        lo, hi = summary["paired_ecf_delta_family_clustered_stratified_95ci"]
        tex.append(f"\\newcommand{{\\testQwen{prefix}DeltaCI}}{{[{lo:+.3f}, {hi:+.3f}]}}")
        tex.append(f"\\newcommand{{\\testQwen{prefix}Slope}}{{{summary['mean_within_family_slope']:.3f}}}")
        lo, hi = summary["slope_family_clustered_stratified_95ci"]
        tex.append(f"\\newcommand{{\\testQwen{prefix}SlopeCI}}{{[{lo:.3f}, {hi:.3f}]}}")
    (REPORTS / "INTERVENTION_RESULTS.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    TEX.write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
