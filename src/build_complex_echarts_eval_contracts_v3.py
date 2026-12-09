"""Request-conditioned component contracts for paired complexity ladders."""
from __future__ import annotations

import json

from build_complex_echarts_eval_contracts_v2 import detailed_component_tokens as v2_tokens
from evaluate_complex_echarts import infer_chart_type


def detailed_component_tokens(option: dict) -> set[str]:
    tokens = set(v2_tokens(option))
    text_style = option.get("textStyle")
    if isinstance(text_style, dict) and text_style.get("fontFamily") is not None:
        tokens.add(f"style:fontFamily:{text_style['fontFamily']}")
    tooltip = option.get("tooltip")
    if isinstance(tooltip, dict) and tooltip.get("order") is not None:
        tokens.add(f"tooltip:order:{tooltip['order']}")
    series = option.get("series", [])
    series = series if isinstance(series, list) else [series]
    if any(isinstance(item, dict)
           and isinstance(item.get("labelLayout"), dict)
           and item["labelLayout"].get("hideOverlap") is True for item in series):
        tokens.add("series-feature:labelLayout:hideOverlap")
    return tokens


def required_tokens(query: str, option: dict) -> list[str]:
    text = query.lower()
    gold = detailed_component_tokens(option)
    chart_type = infer_chart_type(option)
    required = {token for token in gold
                if token == "component:animation-off" or token.startswith("series-objects:")}
    if chart_type in {"area", "stacked_bar", "boxplot", "candlestick", "waterfall", "heatmap"}:
        required.update(token for token in gold
                        if token.startswith("xAxis:type:") or token.startswith("yAxis:type:"))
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
        required.update(token for token in gold
                        if token == "component:radar" or token.startswith("radar-indicators:"))
    if chart_type == "parallel":
        required.update(token for token in gold
                        if token == "component:parallel" or token.startswith("parallel-axes:"))

    phrase_rules = {
        "label": ("series-feature:labels", "label:position:"),
        "tooltip": ("component:tooltip", "tooltip:"),
        "legend": ("component:legend", "legend:"),
        "toolbox": ("component:toolbox", "toolbox:"),
        "controls": ("component:toolbox", "toolbox:"),
        "data-view": ("component:toolbox", "toolbox:feature:dataView"),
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
        "hide overlapping labels": ("series-feature:labelLayout:hideOverlap",),
        "sans-serif": ("style:fontFamily:",),
        "order tooltip entries": ("component:tooltip", "tooltip:order:"),
    }
    for phrase, prefixes in phrase_rules.items():
        if phrase in text:
            required.update(token for token in gold
                            if any(token == prefix or token.startswith(prefix) for prefix in prefixes))
    return sorted(required)

