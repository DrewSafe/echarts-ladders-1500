"""Freeze validation-only L4 leave-one-requirement-bundle-out probes."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from build_complex_echarts_eval_contracts_v3 import required_tokens
from llm_client import Client
from run_local_model_validation_parallel import DIRECT_OPTION_SCHEMA, direct_generation_messages

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/complex_echarts_ladder_validation_v2"
OUT = ROOT / "data/rebuttal_l4_leaveout_v1"
PLAN = ROOT / "results/rebuttal_extra_v1/l4_leaveout_plan.json"
CONFIG = ROOT / "configs/models_multimodel_greedy.json"
GROUPS = ("full", "drop_L1", "drop_L2", "drop_L3", "drop_L4")


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_frozen(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") != contents:
        raise ValueError(f"Frozen file differs: {path}")
    if not path.exists():
        path.write_text(contents, encoding="utf-8")


def main() -> None:
    source_freeze = json.loads((SOURCE / "freeze.json").read_text(encoding="utf-8"))
    for name, digest in source_freeze["sha256"].items():
        if sha(SOURCE / name) != digest:
            raise ValueError(f"Validation source changed: {name}")
    inputs = {r["id"]: r for r in read(SOURCE / "inputs.jsonl")}
    refs = {r["id"]: r for r in read(SOURCE / "private_references.jsonl")}
    meta = {r["id"]: r for r in read(SOURCE / "private_manifest.jsonl")}
    l4 = [r for r in meta.values() if int(r["ladder_level"]) == 4]
    if len(l4) != 24 or Counter(r["chart_type"] for r in l4) != Counter({name: 2 for name in {r["chart_type"] for r in l4}}):
        raise ValueError("Expected 24 validation L4 cases across 12 types")
    public, references, contracts, manifest = [], [], [], []
    for row in sorted(l4, key=lambda r: r["id"]):
        source_id = row["id"]
        prefix = source_id.rsplit("-L", 1)[0]
        base_query = inputs[f"{prefix}-L0"]["query"].rstrip(".")
        full_query = inputs[source_id]["query"]
        if not full_query.startswith(base_query + "; "):
            raise ValueError(f"Noncumulative query: {source_id}")
        suffixes = full_query[len(base_query) + 2:].split("; ")
        if len(suffixes) != 4:
            raise ValueError(f"Expected four requirement bundles: {source_id}")
        for level in (1, 2, 3):
            check = base_query + "; " + "; ".join(suffixes[:level])
            if not check.endswith("."):
                check += "."
            if check != inputs[f"{prefix}-L{level}"]["query"]:
                raise ValueError(f"Ladder prefix changed: {source_id} L{level}")
        option = refs[source_id]["echarts_option"]
        full_tokens = set(required_tokens(full_query, option))
        for condition in GROUPS:
            kept = suffixes if condition == "full" else [part for index, part in enumerate(suffixes, 1)
                                                         if index != int(condition[-1])]
            query = base_query + "; " + "; ".join(kept)
            if not query.endswith("."):
                query += "."
            tokens = set(required_tokens(query, option))
            removed_tokens = sorted(full_tokens - tokens)
            if condition != "full" and not removed_tokens:
                raise ValueError(f"No assessed token removed: {source_id} {condition}")
            ident = f"l4out-{prefix}-{condition}"
            public.append({"id": ident, "query": query, "table_data": inputs[source_id]["table_data"]})
            references.append({"id": ident, "chart_label": row["chart_type"],
                               "echarts_option": option, "gold_signature": refs[source_id]["gold_signature"]})
            contracts.append({"id": ident, "required_component_tokens": sorted(tokens),
                              "contract_source": "post_review_l4_leaveout_v1"})
            manifest.append({"id": ident, "source_l4_id": source_id,
                             "template_family_id": row["template_family_id"],
                             "chart_type": row["chart_type"], "condition": condition,
                             "removed_assessed_tokens": removed_tokens,
                             "source_split": "validation"})
    if len(public) != 120 or len({r["id"] for r in public}) != 120:
        raise ValueError("Expected 120 unique leaveout inputs")
    files = {"inputs.jsonl": public, "private_references.jsonl": references,
             "private_eval_contracts_v3.jsonl": contracts, "private_manifest.jsonl": manifest}
    for name, records in files.items():
        serialized = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records)
        write_frozen(OUT / name, serialized)
    freeze = {"status": "post_review_supplemental_validation_only", "cases": len(public),
              "families": 24, "conditions": list(GROUPS), "heldout_model_calls": 0,
              "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): sha(path)
                                for path in (SOURCE / "freeze.json", SOURCE / "inputs.jsonl",
                                             SOURCE / "private_references.jsonl", SOURCE / "private_manifest.jsonl")},
              "sha256": {name: sha(OUT / name) for name in files}}
    write_frozen(OUT / "freeze.json", json.dumps(freeze, ensure_ascii=False, indent=2) + "\n")
    client = Client("qwen_local", CONFIG)
    requests = [{"id": row["id"], "request_hash": client.request_identity(
        direct_generation_messages(row), DIRECT_OPTION_SCHEMA, max_tokens=4096)[1]}
        for row in public]
    plan = {"status": "post_review_supplemental_validation_only", "condition": "l4_leaveout",
            "cases": 120, "model": "Qwen3-4B-Q4_K_M", "temperature": 0,
            "max_tokens": 4096, "server_slot_context": 10240,
            "source_sha256": {str((OUT / "freeze.json").relative_to(ROOT)).replace("\\", "/"): sha(OUT / "freeze.json"),
                              str(CONFIG.relative_to(ROOT)).replace("\\", "/"): sha(CONFIG)},
            "requests": requests}
    write_frozen(PLAN, json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"cases": len(public), "families": len(l4),
                      "removed_tokens_by_group": {name: sum(len(r["removed_assessed_tokens"])
                                                         for r in manifest if r["condition"] == name)
                                                  for name in GROUPS},
                      "plan_sha256": sha(PLAN)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
