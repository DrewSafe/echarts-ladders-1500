"""Unified evaluator v3 with Executable Constraint Fidelity (ECF)."""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from build_complex_echarts_eval_contracts_v3 import detailed_component_tokens
from evaluate_complex_echarts import (
    NODE, ROOT, data_atoms, f1_multiset, f1_sets, reference_signature_tokens, signature_tokens,
)


def score_one(prediction: dict, reference: dict, contract: dict, execution: dict) -> dict:
    option = prediction.get("echarts_option") if prediction.get("status", "ok") == "ok" else None
    if not isinstance(option, dict):
        return {"ExecRate": 0, "CoreStructF1": 0.0, "ComponentSat": 0.0, "DataF1": 0.0,
                "StructF1": 0.0, "ECF": 0.0, "AllConstraintPass": False,
                "evaluator_version": "complex-echarts-unified-v3"}
    _, _, core_f1 = f1_sets(signature_tokens(option), reference_signature_tokens(reference))
    required = set(contract["required_component_tokens"])
    predicted = detailed_component_tokens(option)
    satisfied = required & predicted
    component_sat = len(satisfied) / len(required) if required else 1.0
    _, _, data_f1 = f1_multiset(data_atoms(option), data_atoms(reference["echarts_option"]))
    exec_rate = int(execution.get("exec_ok") is True)
    struct_f1 = (core_f1 + component_sat) / 2
    ecf = exec_rate * (core_f1 + data_f1 + component_sat) / 3
    strict = exec_rate == 1 and core_f1 == 1.0 and component_sat == 1.0 and data_f1 == 1.0
    return {
        "ExecRate": exec_rate, "CoreStructF1": core_f1,
        "RequiredComponents": len(required), "SatisfiedComponents": len(satisfied),
        "ComponentSat": component_sat, "DataF1": data_f1, "StructF1": struct_f1,
        "ECF": ecf, "AllConstraintPass": strict,
        "predicted_chart_type": next(iter(sorted(signature_tokens(option))), None),
        "exec_error": execution.get("error"), "evaluator_version": "complex-echarts-unified-v3",
    }


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def execute_chunk(predictions: list[dict], timeout_seconds: int) -> dict[str, dict]:
    with tempfile.TemporaryDirectory(prefix="complex-echarts-v3-") as temp_dir:
        source = Path(temp_dir) / "options.jsonl"
        destination = Path(temp_dir) / "exec.jsonl"
        source.write_text("".join(json.dumps({"id": row["id"], "echarts_option": row.get("echarts_option")},
                                                   ensure_ascii=False) + "\n" for row in predictions),
                          encoding="utf-8")
        completed = subprocess.run(
            [str(NODE), str(ROOT / "src/check_echarts_batch.mjs"), "--input", str(source),
             "--output", str(destination)], cwd=ROOT, capture_output=True, text=True,
            timeout=timeout_seconds, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode != 0 or not destination.exists():
            return {row["id"]: {"id": row["id"], "exec_ok": False,
                                      "error": "batch execution check failed"} for row in predictions}
        return {row["id"]: row for row in
                (json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()
                 if line.strip())}


def execute_resilient(predictions: list[dict], chunk_size: int = 10) -> dict[str, dict]:
    """Isolate adversarial options so one renderer hang cannot block a full batch."""
    results: dict[str, dict] = {}
    for start in range(0, len(predictions), chunk_size):
        chunk = predictions[start:start + chunk_size]
        try:
            results.update(execute_chunk(chunk, timeout_seconds=15))
        except subprocess.TimeoutExpired:
            for row in chunk:
                try:
                    results.update(execute_chunk([row], timeout_seconds=8))
                except subprocess.TimeoutExpired:
                    results[row["id"]] = {"id": row["id"], "exec_ok": False,
                                                   "error": "isolated ECharts execution timeout"}
    return results


def evaluate_files(predictions_path: Path, references_path: Path, contracts_path: Path,
                   output_path: Path) -> list[dict]:
    predictions = read_jsonl(predictions_path)
    references = read_jsonl(references_path)
    contracts = {row["id"]: row for row in read_jsonl(contracts_path)}
    predictions_by_id = {row["id"]: row for row in predictions}
    executions = execute_resilient(predictions)
    scores = []
    for reference in references:
        ident = reference["id"]
        prediction = predictions_by_id.get(ident, {"id": ident, "status": "missing"})
        scores.append({"id": ident, **score_one(prediction, reference, contracts[ident],
                                                 executions.get(ident, {}))})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in scores),
                           encoding="utf-8")
    available = [row for row in scores if row["id"] in predictions_by_id]
    print(json.dumps({"reference_cases": len(scores), "predictions_scored": len(available), **{
        metric: sum(float(row[metric]) for row in available) / len(available) if available else 0.0
        for metric in ("ExecRate", "CoreStructF1", "DataF1", "ComponentSat", "ECF", "AllConstraintPass")
    }}))
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--contracts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate_files(args.predictions, args.references, args.contracts, args.output)
