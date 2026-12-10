"""Check published supplemental case sets, scores, and main report aggregates."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def keyed(path: Path, n: int) -> dict[str, dict]:
    rows = jsonl(path)
    result = {row["id"]: row for row in rows}
    assert len(rows) == len(result) == n, path
    return result


def report(name: str) -> dict:
    return json.loads((HERE / "results" / name).read_text(encoding="utf-8"))


def close(a: float, b: float) -> None:
    assert abs(float(a) - float(b)) < 1e-10, (a, b)


def check_scores(name: str, n: int, expected: set[str] | None = None) -> dict[str, dict]:
    scores = keyed(HERE / "results" / name, n)
    if expected is not None:
        assert set(scores) == expected, name
    for row in scores.values():
        close(row["ECF"], float(row["ExecRate"]) *
              (float(row["CoreStructF1"]) + float(row["DataF1"]) +
               float(row["ComponentSat"])) / 3)
    return scores


def mean(rows: dict[str, dict], key: str = "ECF") -> float:
    return sum(float(row[key]) for row in rows.values()) / len(rows)


def main() -> None:
    for line in (HERE / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name

    replication_ids = {row["id"] for row in jsonl(ROOT / "data/splits.jsonl")
                       if row["planned_split"] == "test"}
    direct_original = keyed(ROOT / "results/qwen_replication/scores.jsonl", 240)
    example_original = keyed(ROOT / "results/qwen_same_type_level_unranked_pd/scores.jsonl", 240)
    ids_240 = set(direct_original)
    assert ids_240 == set(example_original) and ids_240 <= replication_ids
    assert len(replication_ids) == 1200

    comparisons = (
        ("qwen_direct_4096_matched_context", "matched_context_4096_plan", 240, ids_240),
        ("qwen_direct_8192", "highcap_plan", 240, ids_240),
        ("qwen_neutral_length_matched_v2", "neutral_length_matched_v2_plan", 240, ids_240),
        ("qwen_single_requirements_v2", "single_request_plan_v2", 390, None),
        ("qwen_l4_leaveout_v1", "l4_leaveout_plan", 120, None),
    )
    model_scores = {}
    for stem, plan_stem, n, expected in comparisons:
        predictions = keyed(HERE / "results" / f"{stem}.jsonl", n)
        scores = check_scores(f"{stem}_scores_v3.jsonl", n, set(predictions))
        plan = report(f"{plan_stem}.json")
        planned = {row["id"]: row["request_hash"] for row in plan["requests"]}
        assert len(planned) == n and set(planned) == set(predictions)
        assert all(row.get("request_hash") == planned[ident]
                   for ident, row in predictions.items() if row["status"] == "ok"), stem
        if expected is not None:
            assert set(predictions) == expected, stem
        model_scores[stem] = scores

    high = report("highcap_report.json")
    neutral = report("neutral_length_matched_v2_report.json")
    close(mean(direct_original), high["overall"]["original"]["ECF"])
    close(mean(model_scores["qwen_direct_4096_matched_context"]),
          high["overall"]["matched_4096"]["ECF"])
    close(mean(model_scores["qwen_direct_8192"]), high["overall"]["highcap"]["ECF"])
    close(mean(model_scores["qwen_neutral_length_matched_v2"]),
          neutral["overall"]["neutral"]["ECF"])
    close(mean(example_original), neutral["overall"]["same_type_level_example"]["ECF"])

    usage = keyed(HERE / "results/neutral_example_prompt_usage.jsonl", 240)
    both = [row for row in usage.values()
            if isinstance(row["neutral_prompt_tokens"], int) and
            isinstance(row["example_prompt_tokens"], int)]
    assert len(both) == neutral["provider_prompt_token_check"]["common_successful_cases"] == 203
    assert all(row["neutral_prompt_tokens"] == row["example_prompt_tokens"] for row in both)

    for family, n in (("rebuttal_single_requirements_v2", 390),
                      ("rebuttal_l4_leaveout_v1", 120)):
        data = HERE / "data" / family
        manifest = keyed(data / "private_manifest.jsonl", n)
        assert set(keyed(data / "inputs.jsonl", n)) == set(manifest)
        assert set(keyed(data / "private_references.jsonl", n)) == set(manifest)
        assert set(keyed(data / "private_eval_contracts_v3.jsonl", n)) == set(manifest)
        model_stem = "qwen_single_requirements_v2" if n == 390 else "qwen_l4_leaveout_v1"
        assert set(model_scores[model_stem]) == set(manifest)
        oracle = "single_v2_oracle_scores.jsonl" if n == 390 else "l4_leaveout_oracle_scores.jsonl"
        oracle_scores = check_scores(oracle, n, set(manifest))
        assert all(row["ECF"] == 1 for row in oracle_scores.values())

    leave_manifest = keyed(HERE / "data/rebuttal_l4_leaveout_v1/private_manifest.jsonl", 120)
    leave_scores = model_scores["qwen_l4_leaveout_v1"]
    unchanged = check_scores("l4_leaveout_no_update_scores_v3.jsonl", 120, set(leave_manifest))
    groups = report("l4_leaveout_report.json")["groups"]
    for condition, summary in groups.items():
        selected = {ident: leave_scores[ident] for ident, row in leave_manifest.items()
                    if row["condition"] == condition}
        selected_unchanged = {ident: unchanged[ident] for ident in selected}
        assert len(selected) == summary["n"] == 24
        close(mean(selected), summary["ecf"])
        close(mean(selected_unchanged), summary["unchanged_full_option_rescored_ecf"])

    print(json.dumps({"status": "verified", "highcap_8192_ecf": mean(model_scores["qwen_direct_8192"]),
                      "neutral_ecf": mean(model_scores["qwen_neutral_length_matched_v2"]),
                      "example_ecf": mean(example_original),
                      "l4_conditions": {k: v["ecf"] for k, v in groups.items()}}, indent=2))


if __name__ == "__main__":
    main()
