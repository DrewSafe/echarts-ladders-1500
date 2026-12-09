"""Unified evaluator for the 12-type Complex-ECharts benchmark.

Primary outputs are executable rendering, core structural fidelity, required
component fidelity, data fidelity, and a strict all-constraint indicator.
The evaluator is deterministic and never reads query text, split labels,
complexity scores, or retrieval metadata.
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
NODE = Path(shutil.which("node") or "node")

TOPOLOGY = {
    "area": "ordered-sequence", "stacked_bar": "categorical", "boxplot": "categorical",
    "candlestick": "ordered-sequence", "heatmap": "matrix", "radar": "multidimensional-axes",
    "treemap": "hierarchy", "waterfall": "categorical", "sankey": "source-target-flow",
    "graph": "node-link", "sunburst": "hierarchy", "parallel": "multidimensional-axes",
}
ENCODINGS = {
    "area": ["x:dimension", "y:measure", "series:category"],
    "stacked_bar": ["x:dimension", "y:measure", "series:category"],
    "boxplot": ["x:dimension", "y:measure"], "candlestick": ["x:dimension", "y:measure"],
    "heatmap": ["x:dimension", "y:dimension", "color:measure"],
    "radar": ["series:category", "area:measure"],
    "treemap": ["area:measure", "color:dimension"],
    "waterfall": ["x:dimension", "y:measure", "color:dimension"],
    "sankey": ["color:dimension", "edge_width:measure"],
    "graph": ["color:dimension", "node_size:measure", "edge_width:measure"],
    "sunburst": ["angle:measure", "color:dimension"],
    "parallel": ["x:dimension", "y:measure", "color:dimension"],
}


def _list(value: Any) -> list:
    if isinstance(value, list):
        return value
    return [value] if isinstance(value, dict) else []


def infer_chart_type(option: dict) -> str | None:
    series = [item for item in _list(option.get("series")) if isinstance(item, dict)]
    if not series:
        return None
    types = [item.get("type") for item in series if isinstance(item, dict)]
    first = types[0] if types else None
    if first == "line" and any(isinstance(item, dict) and item.get("areaStyle") is not None for item in series):
        return "area"
    if first == "bar" and len(series) >= 3:
        names = {str(item.get("name", "")).lower() for item in series if isinstance(item, dict)}
        if {"assist", "increase", "decrease"} <= names:
            return "waterfall"
    if first == "bar" and any(isinstance(item, dict) and item.get("stack") is not None for item in series):
        return "stacked_bar"
    return first if first in TOPOLOGY else None


def signature_tokens(option: dict) -> set[str]:
    chart_type = infer_chart_type(option)
    if chart_type is None:
        return set()
    series = [item for item in _list(option.get("series")) if isinstance(item, dict)]
    logical_count = len(series)
    if chart_type == "radar" and series and isinstance(series[0].get("data"), list):
        logical_count = len(series[0]["data"])
    composition = ["single-series" if logical_count == 1 else "multi-series"]
    if chart_type in {"stacked_bar", "waterfall"}:
        composition.append("stacked")
    if chart_type in {"treemap", "sunburst"}:
        composition.append("hierarchical")
    if chart_type == "area":
        composition.append("area-fill")
    public_type = "bar" if chart_type in {"stacked_bar", "waterfall"} else ("line" if chart_type == "area" else chart_type)
    tokens = {f"chart_type:{public_type}", f"topology:{TOPOLOGY[chart_type]}"}
    tokens.update(f"encoding:{value}" for value in ENCODINGS[chart_type])
    tokens.update(f"composition:{value}" for value in composition)
    return tokens


def reference_signature_tokens(reference: dict) -> set[str]:
    signature = reference.get("gold_signature", {})
    tokens: set[str] = set()
    for field in ("chart_type", "topology", "encodings", "operations", "composition"):
        label = "encoding" if field == "encodings" else ("operation" if field == "operations" else field)
        tokens.update(f"{label}:{value}" for value in signature.get(field, []))
    return tokens


def component_tokens(option: dict) -> set[str]:
    tokens: set[str] = set()
    for key in ("title", "tooltip", "legend", "toolbox", "dataZoom", "visualMap", "aria", "grid", "radar", "parallel"):
        if option.get(key) is not None:
            tokens.add(f"component:{key}")
    if option.get("animation") is False:
        tokens.add("component:animation-off")
    for axis_name in ("xAxis", "yAxis"):
        for axis in _list(option.get(axis_name)):
            if not isinstance(axis, dict):
                continue
            if axis.get("type") is not None:
                tokens.add(f"{axis_name}:type:{axis['type']}")
            if axis.get("name"):
                tokens.add(f"{axis_name}:named")
    series = [item for item in _list(option.get("series")) if isinstance(item, dict)]
    tokens.add(f"series-objects:{len(series)}")
    for item in series:
        for key in ("areaStyle", "stack", "markLine", "markArea", "selectedMode", "select"):
            if item.get(key) is not None:
                tokens.add(f"series-feature:{key}")
        if isinstance(item.get("label"), dict) and item["label"].get("show") is True:
            tokens.add("series-feature:labels")
        if isinstance(item.get("emphasis"), dict) and item["emphasis"].get("focus"):
            tokens.add(f"series-feature:focus:{item['emphasis']['focus']}")
        if item.get("roam") is True:
            tokens.add("series-feature:roam")
        if isinstance(item.get("itemStyle"), dict) and item["itemStyle"].get("borderWidth") is not None:
            tokens.add("series-feature:item-border")
        if isinstance(item.get("lineStyle"), dict) and item["lineStyle"].get("width") is not None:
            tokens.add("series-feature:line-width")
    radar = option.get("radar")
    if isinstance(radar, dict) and isinstance(radar.get("indicator"), list):
        tokens.add(f"radar-indicators:{len(radar['indicator'])}")
    axes = option.get("parallelAxis")
    if isinstance(axes, list):
        tokens.add(f"parallel-axes:{len(axes)}")
    return tokens


def _axis_data(option: dict, name: str) -> list:
    axes = _list(option.get(name))
    return axes[0].get("data", []) if (axes and isinstance(axes[0], dict)
                                        and isinstance(axes[0].get("data"), list)) else []


def _value(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 8)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _value(value[key]) for key in sorted(value) if key not in {"itemStyle", "label", "emphasis", "tooltip"}}
    return str(value)


def _atom(kind: str, key: Any, value: Any) -> str:
    return json.dumps([kind, key, _value(value)], ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _tree_atoms(nodes: list, prefix: tuple = ()) -> list[str]:
    atoms: list[str] = []
    for index, node in enumerate(nodes):
        if not isinstance(node, dict):
            atoms.append(_atom("tree", [*prefix, index], node)); continue
        name = str(node.get("name", index))
        path = (*prefix, name)
        atoms.append(_atom("tree-node", [*prefix, index, name], node.get("value")))
        if isinstance(node.get("children"), list):
            atoms.extend(_tree_atoms(node["children"], path))
    return atoms


def data_atoms(option: dict) -> list[str]:
    chart_type = infer_chart_type(option)
    series = [item for item in _list(option.get("series")) if isinstance(item, dict)]
    if chart_type is None:
        return []
    atoms: list[str] = []
    if chart_type in {"area", "stacked_bar", "boxplot", "candlestick", "waterfall"}:
        categories = _axis_data(option, "xAxis")
        atoms.extend(_atom("x-category", index, value) for index, value in enumerate(categories))
        for sidx, item in enumerate(series):
            name = item.get("name", sidx)
            for index, value in enumerate(item.get("data", []) if isinstance(item.get("data"), list) else []):
                atoms.append(_atom("series-data", [sidx, name, index], value))
    elif chart_type == "heatmap":
        xs, ys = _axis_data(option, "xAxis"), _axis_data(option, "yAxis")
        atoms.extend(_atom("x-category", i, value) for i, value in enumerate(xs))
        atoms.extend(_atom("y-category", i, value) for i, value in enumerate(ys))
        for item in series:
            for cell in item.get("data", []) if isinstance(item.get("data"), list) else []:
                atoms.append(_atom("heat-cell", cell[:2] if isinstance(cell, list) else "item", cell[2] if isinstance(cell, list) and len(cell) > 2 else cell))
    elif chart_type == "radar":
        radar = option.get("radar", {})
        indicators = radar.get("indicator", []) if isinstance(radar, dict) else []
        for index, indicator in enumerate(indicators if isinstance(indicators, list) else []):
            atoms.append(_atom("radar-indicator", index, indicator))
        for item in series:
            for index, entity in enumerate(item.get("data", []) if isinstance(item.get("data"), list) else []):
                atoms.append(_atom("radar-entity", [index, entity.get("name", index) if isinstance(entity, dict) else index], entity.get("value") if isinstance(entity, dict) else entity))
    elif chart_type in {"treemap", "sunburst"}:
        tree_data = series[0].get("data", []) if series else []
        atoms.extend(_tree_atoms(tree_data if isinstance(tree_data, list) else []))
    elif chart_type == "sankey":
        item = series[0] if series else {}
        for node in item.get("data", []) if isinstance(item.get("data"), list) else []:
            atoms.append(_atom("node", node.get("name") if isinstance(node, dict) else "node", node.get("value") if isinstance(node, dict) else node))
        for link in item.get("links", []) if isinstance(item.get("links"), list) else []:
            if isinstance(link, dict):
                atoms.append(_atom("link", [link.get("source"), link.get("target")], link.get("value")))
            else:
                atoms.append(_atom("link", "item", link))
    elif chart_type == "graph":
        item = series[0] if series else {}
        for node in item.get("data", []) if isinstance(item.get("data"), list) else []:
            if isinstance(node, dict):
                atoms.append(_atom("graph-node", node.get("name"), {key: node.get(key) for key in ("value", "category", "symbolSize", "x", "y")}))
            else:
                atoms.append(_atom("graph-node", "node", node))
        links = item.get("links", item.get("edges", []))
        for link in links if isinstance(links, list) else []:
            if isinstance(link, dict):
                atoms.append(_atom("graph-link", [link.get("source"), link.get("target")], link.get("value")))
            else:
                atoms.append(_atom("graph-link", "item", link))
    elif chart_type == "parallel":
        for index, axis in enumerate(option.get("parallelAxis", []) if isinstance(option.get("parallelAxis"), list) else []):
            atoms.append(_atom("parallel-axis", index, {key: axis.get(key) for key in ("dim", "name", "min", "max")}
                               if isinstance(axis, dict) else axis))
        for item in series:
            for index, vector in enumerate(item.get("data", []) if isinstance(item.get("data"), list) else []):
                atoms.append(_atom("parallel-row", index, vector))
    return atoms


def f1_sets(predicted: set[str], expected: set[str]) -> tuple[float, float, float]:
    if not predicted and not expected:
        return 1.0, 1.0, 1.0
    overlap = len(predicted & expected)
    precision = overlap / len(predicted) if predicted else 0.0
    recall = overlap / len(expected) if expected else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def f1_multiset(predicted: list[str], expected: list[str]) -> tuple[float, float, float]:
    pred, gold = Counter(predicted), Counter(expected)
    overlap = sum((pred & gold).values())
    ptotal, gtotal = sum(pred.values()), sum(gold.values())
    precision = overlap / ptotal if ptotal else (1.0 if not gtotal else 0.0)
    recall = overlap / gtotal if gtotal else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def execute_batch(predictions: list[dict]) -> dict[str, dict]:
    with tempfile.TemporaryDirectory(prefix="complex-echarts-eval-") as temp_dir:
        source, destination = Path(temp_dir) / "options.jsonl", Path(temp_dir) / "exec.jsonl"
        source.write_text("".join(json.dumps({"id": row["id"], "echarts_option": row.get("echarts_option")}, ensure_ascii=False) + "\n" for row in predictions), encoding="utf-8")
        completed = subprocess.run(
            [str(NODE), str(ROOT / "src/check_echarts_batch.mjs"), "--input", str(source), "--output", str(destination)],
            cwd=ROOT, capture_output=True, text=True, timeout=max(60, len(predictions) * 2),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode != 0 or not destination.exists():
            return {row["id"]: {"exec_ok": False, "error": "batch execution check failed"} for row in predictions}
        return {row["id"]: row for row in (json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines() if line.strip())}


def score_one(prediction: dict, reference: dict, execution: dict) -> dict:
    option = prediction.get("echarts_option") if prediction.get("status", "ok") == "ok" else None
    if not isinstance(option, dict):
        return {"ExecRate": 0, "CoreStructF1": 0.0, "ComponentF1": 0.0, "DataF1": 0.0, "StructF1": 0.0, "AllConstraintPass": False}
    gold_option = reference["echarts_option"]
    pred_core, gold_core = signature_tokens(option), reference_signature_tokens(reference)
    cp, cr, core_f1 = f1_sets(pred_core, gold_core)
    pred_components, gold_components = component_tokens(option), component_tokens(gold_option)
    xp, xr, component_f1 = f1_sets(pred_components, gold_components)
    dp, dr, data_f1 = f1_multiset(data_atoms(option), data_atoms(gold_option))
    struct_f1 = (core_f1 + component_f1) / 2
    exec_rate = int(execution.get("exec_ok") is True)
    strict = exec_rate == 1 and core_f1 == 1.0 and xr == 1.0 and data_f1 == 1.0
    return {
        "ExecRate": exec_rate, "CoreStructPrecision": cp, "CoreStructRecall": cr, "CoreStructF1": core_f1,
        "ComponentPrecision": xp, "ComponentRecall": xr, "ComponentF1": component_f1,
        "DataPrecision": dp, "DataRecall": dr, "DataF1": data_f1,
        "StructF1": struct_f1, "AllConstraintPass": strict,
        "predicted_chart_type": infer_chart_type(option), "exec_error": execution.get("error"),
        "evaluator_version": "complex-echarts-unified-v1",
    }


def evaluate_files(predictions_path: Path, references_path: Path, output_path: Path) -> dict:
    predictions = [json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    references = [json.loads(line) for line in references_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    prediction_by_id = {row["id"]: row for row in predictions}
    execution = execute_batch(predictions)
    results = []
    for reference in references:
        prediction = prediction_by_id.get(reference["id"])
        if prediction is None:
            score = {"ExecRate": 0, "CoreStructF1": 0.0, "ComponentF1": 0.0, "DataF1": 0.0, "StructF1": 0.0, "AllConstraintPass": False, "evaluator_version": "complex-echarts-unified-v1"}
        else:
            score = score_one(prediction, reference, execution.get(reference["id"], {}))
        results.append({"id": reference["id"], **score})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results), encoding="utf-8")
    summary = {
        "cases": len(results), "ExecRate": sum(row["ExecRate"] for row in results) / len(results),
        "StructF1": sum(row["StructF1"] for row in results) / len(results),
        "DataF1": sum(row["DataF1"] for row in results) / len(results),
        "AllConstraintRate": sum(row["AllConstraintPass"] for row in results) / len(results),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate_files(args.predictions, args.references, args.output)
