"""Recompute rebuttal diagnostics from the public bundle, without model calls."""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from build_complex_echarts_eval_contracts_v3 import detailed_component_tokens  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def main() -> None:
    meta = {row["id"]: row for row in read_jsonl(ROOT / "data/splits.jsonl")}
    inputs = {row["id"]: row for row in read_jsonl(ROOT / "data/inputs.jsonl")}
    contracts = {row["id"]: set(row["required_component_tokens"])
                 for row in read_jsonl(ROOT / "data/contracts.jsonl")}
    full_pred = {row["id"]: row for row in read_jsonl(ROOT / "results/qwen_full/predictions.jsonl")}
    full_scores = {row["id"]: row for row in read_jsonl(ROOT / "results/qwen_full/scores.jsonl")}
    levels: dict[int, list[dict]] = defaultdict(list)
    family: dict[str, dict[int, str]] = defaultdict(dict)
    for ident, score in full_scores.items():
        m = meta[ident]
        levels[m["ladder_level"]].append(score)
        family[m["template_family_id"]][m["ladder_level"]] = ident
    assert len(family) == 240 and all(set(rows) == set(range(5)) for rows in family.values())
    transitions = {}
    for level in range(4):
        previously = retained = new = newly_satisfied = 0
        for ladder in family.values():
            old_id, new_id = ladder[level], ladder[level + 1]
            old_req, new_req = contracts[old_id], contracts[new_id]
            assert old_req < new_req
            old_option, new_option = (full_pred[old_id].get("echarts_option"),
                                      full_pred[new_id].get("echarts_option"))
            old_tokens = detailed_component_tokens(old_option) if isinstance(old_option, dict) else set()
            new_tokens = detailed_component_tokens(new_option) if isinstance(new_option, dict) else set()
            satisfied = old_req & old_tokens
            added = new_req - old_req
            previously += len(satisfied)
            retained += len(satisfied & new_tokens)
            new += len(added)
            newly_satisfied += len(added & new_tokens)
        transitions[f"L{level}-L{level+1}"] = {
            "previously_satisfied_count": previously,
            "retained_count": retained,
            "retention_rate": retained / previously,
            "new_obligation_count": new,
            "newly_satisfied_count": newly_satisfied,
            "new_satisfaction_rate": newly_satisfied / new,
            "definition": "Micro-averaged contract-token presence; independent of renderer gate."
        }
    per_level = {}
    for level, rows in sorted(levels.items()):
        executable = [row for row in rows if row["ExecRate"]]
        per_level[f"L{level}"] = {
            "cases": len(rows), "execution_rate": len(executable) / len(rows),
            "mean_ecf": sum(row["ECF"] for row in rows) / len(rows),
            "mean_ecf_given_execution": sum(row["ECF"] for row in executable) / len(executable),
            "length_errors": sum(full_pred[row["id"]].get("error_category") == "length" for row in rows)
        }
    by_type: dict[str, list[dict]] = defaultdict(list)
    for ident, row in full_scores.items():
        by_type[meta[ident]["chart_type"]].append(row)
    type_ecf = {name: sum(row["ECF"] for row in rows) / len(rows)
                for name, rows in sorted(by_type.items())}
    assert all(len(rows) == 100 for rows in by_type.values())
    micro = sum(row["ECF"] for row in full_scores.values()) / len(full_scores)
    macro = sum(type_ecf.values()) / len(type_ecf)
    assert abs(micro - macro) < 1e-12

    corpus = [row for ident, row in inputs.items() if meta[ident]["planned_split"] == "retrieval"]
    docs = [tokens(row["query"]) for row in corpus]
    df = Counter(token for doc in docs for token in set(doc))
    idf = {token: math.log((len(docs) + 1) / (count + 1)) + 1 for token, count in df.items()}

    def vector(text: str) -> dict[str, float]:
        counts = Counter(tokens(text))
        raw = {token: (1 + math.log(count)) * idf.get(token, 0.0) for token, count in counts.items()}
        norm = math.sqrt(sum(value * value for value in raw.values())) or 1.0
        return {token: value / norm for token, value in raw.items()}

    corpus_vec = {row["id"]: vector(row["query"]) for row in corpus}
    retrieval = {}
    for stem in ("rag1", "rag1_pattern_disjoint", "type_shot1"):
        plan = read_jsonl(ROOT / f"data/intervention_plans/{stem}.jsonl")
        values = []
        level_match = type_match = family_overlap = 0
        for row in plan:
            ident, demo = row["id"], row["demonstration_id"]
            query = vector(inputs[ident]["query"])
            similarity = sum(value * corpus_vec[demo].get(token, 0.0)
                             for token, value in query.items())
            values.append(similarity)
            level_match += meta[ident]["ladder_level"] == meta[demo]["ladder_level"]
            type_match += meta[ident]["chart_type"] == meta[demo]["chart_type"]
            family_overlap += meta[ident]["template_family_id"] == meta[demo]["template_family_id"]
            assert meta[demo]["planned_split"] == "retrieval"
        retrieval[stem] = {
            "cases": len(plan), "mean_cosine": sum(values) / len(values),
            "cosine_ge_0_98": sum(value >= 0.98 for value in values),
            "cosine_ge_0_999999": sum(value >= 0.999999 for value in values),
            "level_match_rate": level_match / len(plan), "type_match_rate": type_match / len(plan),
            "family_overlap_count": family_overlap,
        }
    assert retrieval["rag1_pattern_disjoint"]["cosine_ge_0_98"] == 0
    report = {
        "aggregation": {"rule": "Score each prediction after gate; then mean by chart type; then mean across 12 types.",
                        "qwen_full_case_mean": micro, "qwen_full_type_macro_mean": macro,
                        "qwen_full_type_ecf": type_ecf},
        "l0_component_contract": {"min_required": min(len(contracts[row["id"]]) for row in levels[0]),
                                  "max_required": max(len(contracts[row["id"]]) for row in levels[0]),
                                  "empty_count": sum(not contracts[row["id"]] for row in levels[0])},
        "per_level": per_level, "transitions": transitions, "retrieval_selection": retrieval,
        "status_counts": dict(Counter(row["status"] for row in full_pred.values())),
        "analysis_boundary": "This original-run diagnostic does not incorporate the separately reported post-review controls."
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
