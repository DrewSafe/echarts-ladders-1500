"""Freeze validation-only, one-request-at-a-time ECharts probes.

Each variant starts from its family's L0 query and option and adds exactly one
ladder obligation. Held-out inputs, references, contracts, and scores are not read.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

from build_complex_echarts_eval_contracts_v3 import required_tokens
from build_complex_echarts_ladders_v2 import CARTESIAN, HIERARCHICAL_RELATIONAL, append_requirement

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/complex_echarts_ladder_validation_v2"
OUT = ROOT / "data/rebuttal_single_requirements_v2"
SPECS = {
    "labels": "Show labels on every series",
    "hide_overlap": "Hide overlapping labels",
    "white_background": "Use a white background",
    "sans_serif": "Use sans-serif typography",
    "dark_border": "Use dark mark borders",
    "one_pixel_border": "Use one-pixel mark borders",
    "confined_tooltip": "Keep the tooltip confined within the chart",
    "ordered_tooltip": "Order tooltip entries by ascending series order",
    "scroll_legend": "Use a scroll legend",
    "horizontal_legend": "Use a horizontal legend",
    "aria": "Enable ECharts ARIA descriptions",
    "decal": "Enable ECharts ARIA decal patterns",
    "restore": "Provide a restore control in the toolbox",
    "export": "Provide an export-image control in the toolbox",
    "read_only_view": "Provide a read-only data-view control in the toolbox",
    "inside_zoom": "Provide inside zoom",
    "zoom_slider": "Provide a zoom slider",
    "roam": "Allow pan and zoom",
}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def series(option: dict) -> list[dict]:
    items = option.get("series", [])
    items = items if isinstance(items, list) else [items]
    if not items or not all(isinstance(item, dict) for item in items):
        raise ValueError("Expected nonempty dictionary series")
    return items


def zooms(option: dict) -> list[dict]:
    items = option.get("dataZoom", [])
    items = items if isinstance(items, list) else [items]
    return [item for item in items if isinstance(item, dict)]


def applicable(kind: str, chart_type: str) -> bool:
    if kind in ("inside_zoom", "zoom_slider"):
        return chart_type in CARTESIAN
    if kind == "roam":
        return chart_type in HIERARCHICAL_RELATIONAL
    return True


def satisfied(option: dict, kind: str) -> bool:
    ss = series(option)
    if kind == "labels":
        return all(isinstance(s.get("label"), dict) and s["label"].get("show") is True for s in ss)
    if kind == "hide_overlap":
        return all(isinstance(s.get("labelLayout"), dict) and s["labelLayout"].get("hideOverlap") is True for s in ss)
    if kind == "white_background":
        return option.get("backgroundColor") == "#ffffff"
    if kind == "sans_serif":
        return isinstance(option.get("textStyle"), dict) and option["textStyle"].get("fontFamily") == "sans-serif"
    if kind == "dark_border":
        return all(isinstance(s.get("itemStyle"), dict) and s["itemStyle"].get("borderColor") == "#334155" for s in ss)
    if kind == "one_pixel_border":
        return all(isinstance(s.get("itemStyle"), dict) and s["itemStyle"].get("borderWidth") == 1 for s in ss)
    if kind == "confined_tooltip":
        return isinstance(option.get("tooltip"), dict) and option["tooltip"].get("confine") is True
    if kind == "ordered_tooltip":
        return isinstance(option.get("tooltip"), dict) and option["tooltip"].get("order") == "seriesAsc"
    if kind == "scroll_legend":
        return isinstance(option.get("legend"), dict) and option["legend"].get("type") == "scroll"
    if kind == "horizontal_legend":
        return isinstance(option.get("legend"), dict) and option["legend"].get("orient") == "horizontal"
    if kind == "aria":
        aria = option.get("aria")
        return isinstance(aria, dict) and aria.get("enabled") is True and isinstance(aria.get("label"), dict) and aria["label"].get("enabled") is True
    if kind == "decal":
        aria = option.get("aria")
        return isinstance(aria, dict) and isinstance(aria.get("decal"), dict) and aria["decal"].get("show") is True
    if kind in ("restore", "export", "read_only_view"):
        toolbox = option.get("toolbox")
        features = toolbox.get("feature") if isinstance(toolbox, dict) else None
        if not isinstance(features, dict):
            return False
        if kind == "read_only_view":
            return isinstance(features.get("dataView"), dict) and features["dataView"].get("readOnly") is True
        return isinstance(features.get("restore" if kind == "restore" else "saveAsImage"), dict)
    if kind in ("inside_zoom", "zoom_slider"):
        return any(z.get("type") == ("inside" if kind == "inside_zoom" else "slider") for z in zooms(option))
    if kind == "roam":
        return all(s.get("roam") is True for s in ss)
    raise ValueError(kind)


def apply(option: dict, kind: str) -> dict:
    option = copy.deepcopy(option)
    ss = series(option)
    if kind == "labels":
        for s in ss:
            s.setdefault("label", {})["show"] = True
    elif kind == "hide_overlap":
        for s in ss:
            s.setdefault("labelLayout", {})["hideOverlap"] = True
    elif kind == "white_background":
        option["backgroundColor"] = "#ffffff"
    elif kind == "sans_serif":
        option.setdefault("textStyle", {})["fontFamily"] = "sans-serif"
    elif kind in ("dark_border", "one_pixel_border"):
        for s in ss:
            s.setdefault("itemStyle", {})["borderColor" if kind == "dark_border" else "borderWidth"] = "#334155" if kind == "dark_border" else 1
    elif kind in ("confined_tooltip", "ordered_tooltip"):
        option.setdefault("tooltip", {})["confine" if kind == "confined_tooltip" else "order"] = True if kind == "confined_tooltip" else "seriesAsc"
    elif kind in ("scroll_legend", "horizontal_legend"):
        option.setdefault("legend", {})["type" if kind == "scroll_legend" else "orient"] = "scroll" if kind == "scroll_legend" else "horizontal"
    elif kind == "aria":
        aria = option.setdefault("aria", {})
        aria["enabled"] = True
        aria.setdefault("label", {})["enabled"] = True
    elif kind == "decal":
        option.setdefault("aria", {}).setdefault("decal", {})["show"] = True
    elif kind in ("restore", "export", "read_only_view"):
        features = option.setdefault("toolbox", {}).setdefault("feature", {})
        if kind == "read_only_view":
            features["dataView"] = {"readOnly": True}
        else:
            features["restore" if kind == "restore" else "saveAsImage"] = {}
    elif kind in ("inside_zoom", "zoom_slider"):
        current = option.get("dataZoom")
        if not isinstance(current, list):
            current = [] if current is None else [current]
        current.append({"type": "inside" if kind == "inside_zoom" else "slider"})
        option["dataZoom"] = current
    elif kind == "roam":
        for s in ss:
            s["roam"] = True
    else:
        raise ValueError(kind)
    if not satisfied(option, kind):
        raise AssertionError(f"Gold mutation failed: {kind}")
    return option


def main() -> None:
    freeze = json.loads((SOURCE / "freeze.json").read_text(encoding="utf-8"))
    for name, digest in freeze["sha256"].items():
        if sha(SOURCE / name) != digest:
            raise ValueError(f"Validation package changed: {name}")
    inputs = {r["id"]: r for r in read(SOURCE / "inputs.jsonl")}
    refs = {r["id"]: r for r in read(SOURCE / "private_references.jsonl")}
    meta = [r for r in read(SOURCE / "private_manifest.jsonl") if int(r["ladder_level"]) == 0]
    if len(meta) != 24 or Counter(r["chart_type"] for r in meta) != Counter({name: 2 for name in set(r["chart_type"] for r in meta)}):
        raise ValueError("Expected two validation L0 families for each of 12 types")
    public, references, contracts, manifest = [], [], [], []
    for row in sorted(meta, key=lambda r: r["id"]):
        source_id = row["id"]
        source = inputs[source_id]
        base = refs[source_id]["echarts_option"]
        chart_type = row["chart_type"]
        base_tokens = set(required_tokens(source["query"], base))
        for kind in ("base", *SPECS):
            if kind != "base" and (not applicable(kind, chart_type) or satisfied(base, kind)):
                continue
            option = copy.deepcopy(base) if kind == "base" else apply(base, kind)
            query = source["query"] if kind == "base" else append_requirement(source["query"], SPECS[kind])
            ident = f"creq-{source_id}-{kind}"
            tokens = set(required_tokens(query, option))
            public.append({"id": ident, "query": query, "table_data": source["table_data"]})
            references.append({"id": ident, "chart_label": chart_type, "echarts_option": option,
                               "gold_signature": copy.deepcopy(refs[source_id]["gold_signature"])})
            contracts.append({"id": ident, "required_component_tokens": sorted(tokens),
                              "contract_source": "post_review_single_requirement_v2"})
            manifest.append({"id": ident, "base_id": source_id, "chart_type": chart_type,
                             "template_family_id": row["template_family_id"], "requirement": kind,
                             "new_v3_contract_tokens": sorted(tokens - base_tokens),
                             "targeted_exact_check": kind != "base", "source_split": "validation"})
    files = {"inputs.jsonl": public, "private_references.jsonl": references,
             "private_eval_contracts_v3.jsonl": contracts, "private_manifest.jsonl": manifest}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, records in files.items():
        serialized = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records)
        path = OUT / name
        if path.exists() and path.read_text(encoding="utf-8") != serialized:
            raise ValueError(f"Existing probe file differs: {name}")
        if not path.exists():
            path.write_text(serialized, encoding="utf-8")
    summary = {"status": "post_review_supplemental_validation_only", "cases": len(public),
               "base_cases": sum(r["requirement"] == "base" for r in manifest),
               "by_requirement": dict(Counter(r["requirement"] for r in manifest)),
               "heldout_inputs_read": False, "heldout_model_calls": 0,
               "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): sha(path)
                                 for path in (SOURCE / "freeze.json", SOURCE / "inputs.jsonl",
                                              SOURCE / "private_references.jsonl", SOURCE / "private_manifest.jsonl")},
               "sha256": {name: sha(OUT / name) for name in files}}
    path = OUT / "freeze.json"
    serialized = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != serialized:
        raise ValueError("Existing probe freeze differs")
    if not path.exists():
        path.write_text(serialized, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
