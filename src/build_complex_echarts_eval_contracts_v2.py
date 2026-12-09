"""Freeze query-explicit component requirements before model evaluation."""
from __future__ import annotations

import json
from pathlib import Path

from evaluate_complex_echarts import component_tokens, infer_chart_type


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/echarts_controlled_1500_v3"


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def detailed_component_tokens(option: dict) -> set[str]:
    tokens = set(component_tokens(option))
    for item in option.get("dataZoom", []) if isinstance(option.get("dataZoom"), list) else []:
        if isinstance(item, dict) and item.get("type"):
            tokens.add(f"dataZoom:type:{item['type']}")
    tooltip = option.get("tooltip")
    if isinstance(tooltip, dict):
        for key in ("trigger", "confine"):
            if key in tooltip:
                tokens.add(f"tooltip:{key}:{json.dumps(tooltip[key], sort_keys=True)}")
        pointer = tooltip.get("axisPointer")
        if isinstance(pointer, dict) and pointer.get("type"):
            tokens.add(f"tooltip:axisPointer:{pointer['type']}")
    toolbox = option.get("toolbox")
    if isinstance(toolbox, dict):
        for feature in sorted(toolbox.get("feature", {})):
            tokens.add(f"toolbox:feature:{feature}")
        if toolbox.get("right") is not None:
            tokens.add(f"toolbox:right:{toolbox['right']}")
    legend = option.get("legend")
    if isinstance(legend, dict):
        for key in ("type", "orient", "top"):
            if legend.get(key) is not None:
                tokens.add(f"legend:{key}:{legend[key]}")
    title = option.get("title")
    if isinstance(title, dict):
        if title.get("subtext"):
            tokens.add("title:subtitle")
        if title.get("left") is not None:
            tokens.add(f"title:left:{title['left']}")
    aria = option.get("aria")
    if isinstance(aria, dict):
        if aria.get("enabled") is True:
            tokens.add("aria:enabled")
        if isinstance(aria.get("decal"), dict) and aria["decal"].get("show") is True:
            tokens.add("aria:decal")
    if isinstance(option.get("color"), list):
        tokens.add("style:palette:" + json.dumps(option["color"], separators=(",", ":")))
    if option.get("backgroundColor") is not None:
        tokens.add(f"style:background:{option['backgroundColor']}")
    series = option.get("series", [])
    series = series if isinstance(series, list) else [series]
    for item in series:
        if not isinstance(item, dict):
            continue
        label = item.get("label")
        if isinstance(label, dict) and label.get("position") is not None:
            tokens.add(f"label:position:{label['position']}")
    return tokens


def required_tokens(query: str, option: dict) -> list[str]:
    text = query.lower()
    gold = detailed_component_tokens(option)
    chart_type = infer_chart_type(option)
    required: set[str] = {token for token in gold if token == "component:animation-off" or token.startswith("series-objects:")}

    # Geometry-defining option components are required even when their ECharts
    # spelling is implicit in the natural-language chart type.
    if chart_type in {"area", "stacked_bar", "boxplot", "candlestick", "waterfall", "heatmap"}:
        required.update(token for token in gold if token.startswith("xAxis:type:") or token.startswith("yAxis:type:"))
    if "x-axis" in text or "y-axis" in text or " axis" in text:
        required.update(token for token in gold if token.endswith(":named"))
    if chart_type == "area":
        required.add("series-feature:areaStyle")
    if chart_type in {"stacked_bar", "waterfall"}:
        required.add("series-feature:stack")
    if chart_type == "heatmap":
        required.add("component:visualMap")
    if chart_type == "candlestick":
        required.add("component:dataZoom")
    if chart_type == "radar":
        required.update(token for token in gold if token == "component:radar" or token.startswith("radar-indicators:"))
    if chart_type == "parallel":
        required.update(token for token in gold if token == "component:parallel" or token.startswith("parallel-axes:"))

    phrase_rules = {
        "label": ("series-feature:labels", "label:position:"),
        "tooltip": ("component:tooltip", "tooltip:"),
        "legend": ("component:legend", "legend:"),
        "toolbox": ("component:toolbox", "toolbox:"),
        "controls": ("component:toolbox", "toolbox:"),
        "zoom slider": ("component:dataZoom", "dataZoom:type:"),
        "inside zoom": ("component:dataZoom", "dataZoom:type:"),
        "pan and zoom": ("series-feature:roam",),
        "roam": ("series-feature:roam",),
        "emphasis": ("series-feature:focus:",),
        "hover": ("series-feature:focus:",),
        "contained layout": ("component:grid",),
        "border": ("series-feature:item-border",),
        "two-pixel": ("series-feature:line-width",),
        "selection": ("series-feature:selectedMode", "series-feature:select"),
        "aria": ("component:aria", "aria:"),
        "reference line": ("series-feature:markLine",),
        "subtitle": ("component:title", "title:subtitle"),
        "upper left": ("component:title", "title:left:"),
        "upper right": ("component:toolbox", "toolbox:right:"),
        "five-color palette": ("style:palette:",),
        "fixed palette": ("style:palette:",),
        "white-background": ("style:background:",),
    }
    for phrase, prefixes in phrase_rules.items():
        if phrase in text:
            required.update(token for token in gold if any(token == prefix or token.startswith(prefix) for prefix in prefixes))
    return sorted(required)


def build() -> None:
    inputs, references = read(BASE / "inputs.jsonl"), read(BASE / "references.jsonl")
    if [row["id"] for row in inputs] != [row["id"] for row in references]:
        raise ValueError("Input/reference IDs do not align")
    contracts = [{
        "id": source["id"],
        "required_component_tokens": required_tokens(source["query"], reference["echarts_option"]),
        "contract_source": "query_explicit_plus_geometry_essential_v2",
    } for source, reference in zip(inputs, references)]
    path = BASE / "eval_contracts_v2.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in contracts), encoding="utf-8")
    print(json.dumps({
        "contracts": len(contracts),
        "minimum_requirements": min(len(row["required_component_tokens"]) for row in contracts),
        "maximum_requirements": max(len(row["required_component_tokens"]) for row in contracts),
    }))


if __name__ == "__main__":
    build()
