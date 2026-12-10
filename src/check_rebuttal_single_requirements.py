"""Semantic spot-check for representation variants in single-obligation probes.

The frozen exact checker remains the primary operational measure. This module
adds a declared, limited equivalence check for a few CSS/ECharts encodings so
that exact-string mismatches can be reported separately from real omissions.
"""
from __future__ import annotations

import re

from build_rebuttal_single_requirements import satisfied, series


def rgb(value: object) -> tuple[int, int, int] | None:
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    if value == "white":
        return (255, 255, 255)
    if value == "black":
        return (0, 0, 0)
    if re.fullmatch(r"#[0-9a-f]{3}", value):
        return tuple(int(ch * 2, 16) for ch in value[1:])
    if re.fullmatch(r"#[0-9a-f]{6}", value):
        return tuple(int(value[index:index + 2], 16) for index in (1, 3, 5))
    match = re.fullmatch(r"rgba?\(\s*(\d{1,3})\s*[, ]\s*(\d{1,3})\s*[, ]\s*(\d{1,3})(?:\s*[,/]\s*(?:1(?:\.0+)?))?\s*\)", value)
    if match:
        channels = tuple(int(match.group(index)) for index in (1, 2, 3))
        return channels if all(channel <= 255 for channel in channels) else None
    return None


def semantically_satisfied(option: dict, kind: str) -> bool:
    if kind == "white_background":
        return rgb(option.get("backgroundColor")) == (255, 255, 255)
    if kind == "dark_border":
        for item in series(option):
            style = item.get("itemStyle")
            color = rgb(style.get("borderColor")) if isinstance(style, dict) else None
            if color is None or sum(channel * weight for channel, weight in zip(color, (.2126, .7152, .0722))) / 255 > .35:
                return False
        return True
    if kind == "sans_serif":
        style = option.get("textStyle")
        family = style.get("fontFamily") if isinstance(style, dict) else None
        if not isinstance(family, str):
            return False
        names = {name.strip().strip("'\"").lower() for name in family.split(",")}
        return bool(names & {"sans-serif", "arial", "helvetica", "roboto", "inter", "calibri", "segoe ui"})
    if kind == "aria":
        aria = option.get("aria")
        if not isinstance(aria, dict) or aria.get("enabled") is not True:
            return False
        label = aria.get("label")
        return label is None or (isinstance(label, dict) and label.get("enabled") is not False)
    if kind == "decal":
        aria = option.get("aria")
        return isinstance(aria, dict) and aria.get("enabled") is not False and isinstance(aria.get("decal"), dict) and aria["decal"].get("show") is True
    return satisfied(option, kind)
