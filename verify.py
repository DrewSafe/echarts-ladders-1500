"""Verify the public ECharts-Ladders bundle without model access."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from evaluate_complex_echarts_v3 import execute_resilient, score_one  # noqa: E402

METRICS = ("ExecRate", "CoreStructF1", "DataF1", "ComponentSat", "ECF", "AllConstraintPass")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rerender-sample", type=int, default=0,
                        help="Re-execute this many Qwen-full outputs with ECharts 6.0.0")
    args = parser.parse_args()
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        assert actual == expected, f"Release hash mismatch: {relative}"

    meta = read_jsonl(ROOT / "data/splits.jsonl")
    inputs = read_jsonl(ROOT / "data/inputs.jsonl")
    references = {row["id"]: row for row in read_jsonl(ROOT / "data/references.jsonl")}
    contracts = {row["id"]: row for row in read_jsonl(ROOT / "data/contracts.jsonl")}
    ids = {row["id"] for row in meta}
    assert len(ids) == len(inputs) == len(references) == len(contracts) == 1500
    families: dict[str, list[dict]] = defaultdict(list)
    for row in meta:
        families[row["template_family_id"]].append(row)
    assert len(families) == 300
    assert all(len(rows) == 5 and {r["ladder_level"] for r in rows} == set(range(5))
               and len({r["planned_split"] for r in rows}) == 1 for rows in families.values())
    assert Counter(row["planned_split"] for row in meta) == {
        "retrieval": 180, "validation": 120, "test": 1200}
    assert Counter(row["chart_type"] for row in meta if row["planned_split"] == "test") == {
        name: 100 for name in {row["chart_type"] for row in meta}}
    for rows in families.values():
        rows.sort(key=lambda row: row["ladder_level"])
        first_table = next(item["table_data"] for item in inputs if item["id"] == rows[0]["id"])
        assert all(next(item["table_data"] for item in inputs if item["id"] == row["id"]) == first_table
                   for row in rows)

    scenario_summary = json.loads((ROOT / "scenario_summary.json").read_text(encoding="utf-8"))
    actual_summary = {}
    for name, declared in scenario_summary.items():
        predictions = {row["id"]: row for row in read_jsonl(ROOT / f"results/{name}/predictions.jsonl")}
        scores = {row["id"]: row for row in read_jsonl(ROOT / f"results/{name}/scores.jsonl")}
        assert len(predictions) == len(scores) == declared["cases"]
        assert set(predictions) == set(scores)
        for ident, stored in scores.items():
            recomputed = score_one(predictions[ident], references[ident], contracts[ident],
                                   {"exec_ok": bool(stored["ExecRate"])})
            for metric in METRICS:
                a, b = recomputed[metric], stored[metric]
                assert abs(float(a) - float(b)) < 1e-12, (name, ident, metric, a, b)
        ecf = sum(float(row["ECF"]) for row in scores.values()) / len(scores)
        assert abs(ecf - declared["mean_ecf"]) < 1e-12
        actual_summary[name] = {"cases": len(scores), "mean_ecf": round(ecf, 6)}

    if args.rerender_sample:
        predictions = read_jsonl(ROOT / "results/qwen_full/predictions.jsonl")[:args.rerender_sample]
        stored = {row["id"]: row for row in read_jsonl(ROOT / "results/qwen_full/scores.jsonl")}
        rerendered = execute_resilient(predictions)
        assert len(rerendered) == len(predictions)
        assert all(int(rerendered[row["id"]]["exec_ok"]) == stored[row["id"]]["ExecRate"]
                   for row in predictions), "ECharts execution differs from stored score"
    print(json.dumps({"integrity": "passed", "families": len(families),
                      "scenarios": actual_summary, "rerendered": args.rerender_sample}, indent=2))


if __name__ == "__main__":
    main()
