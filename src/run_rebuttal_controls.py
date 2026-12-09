"""Frozen post-review controls on the existing 240 held-out Qwen cases.

Selection reads held-out queries and public split metadata, but never test
references, contracts, scores, or prior model outputs. Demonstrations come
only from the retrieval split. These controls are supplemental, not part of
the originally frozen paper experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from llm_client import Client, LLMError
from llm_pipeline import validate_option
from run_ladder_interventions import SYSTEM
from run_local_model_validation_parallel import DIRECT_OPTION_SCHEMA


ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data/echarts_complexity_ladders_v2"
TARGET = ROOT / "data/complex_echarts_ladder_replication_v2"
CONFIG = ROOT / "configs/models_multimodel_greedy.json"
OUT = ROOT / "results/rebuttal_controls_v1"
CONDITIONS = ("same_type_level_unranked_pd", "cross_type_level_tfidf_pd")
MAX_TOKENS = 4096
THRESHOLD = 0.98


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def build_plan(condition: str) -> tuple[dict, list[dict]]:
    metadata = {row["id"]: row for row in read_jsonl(MASTER / "manifest.jsonl")}
    inputs = {row["id"]: row for row in read_jsonl(MASTER / "inputs.jsonl")}
    targets = read_jsonl(TARGET / "inputs.jsonl")
    retrieval = [row for row in metadata.values() if row["planned_split"] == "retrieval"]
    assert len(targets) == 240 and len(retrieval) == 180
    assert all(set(row) == {"id", "query", "table_data"} for row in targets)
    assert not ({metadata[row["id"]]["template_family_id"] for row in targets} &
                {row["template_family_id"] for row in retrieval})

    docs = [tokens(inputs[row["id"]]["query"]) for row in retrieval]
    df = Counter(token for doc in docs for token in set(doc))
    idf = {token: math.log((len(docs) + 1) / (count + 1)) + 1 for token, count in df.items()}

    def vector(text: str) -> dict[str, float]:
        counts = Counter(tokens(text))
        raw = {token: (1 + math.log(count)) * idf.get(token, 0.0)
               for token, count in counts.items()}
        norm = math.sqrt(sum(value * value for value in raw.values())) or 1.0
        return {token: value / norm for token, value in raw.items()}

    corpus_vectors = {row["id"]: vector(inputs[row["id"]]["query"]) for row in retrieval}
    refs = {row["id"]: row for row in read_jsonl(MASTER / "references.jsonl")
            if metadata[row["id"]]["planned_split"] == "retrieval"}
    assert len(refs) == 180
    client = Client("qwen_local", CONFIG)
    requests = []
    candidates_min = 999
    for target in targets:
        ident = target["id"]
        target_meta = metadata[ident]
        qvec = vector(target["query"])
        eligible = []
        for candidate in retrieval:
            same_level = candidate["ladder_level"] == target_meta["ladder_level"]
            same_type = candidate["chart_type"] == target_meta["chart_type"]
            if not same_level or (same_type != (condition == "same_type_level_unranked_pd")):
                continue
            similarity = sum(value * corpus_vectors[candidate["id"]].get(token, 0.0)
                             for token, value in qvec.items())
            if similarity < THRESHOLD:
                eligible.append((candidate, similarity))
        if not eligible:
            raise ValueError(f"No eligible demonstration for {ident}")
        candidates_min = min(candidates_min, len(eligible))
        if condition == "same_type_level_unranked_pd":
            # No query score enters this ordering after the shared <0.98 eligibility filter.
            selected, similarity = min(eligible, key=lambda pair: hashlib.sha256(
                f"rebuttal-v1|{ident}|{pair[0]['id']}".encode()).hexdigest())
            method = "sha256_deterministic_unranked_same_type_level_cosine_below_0.98"
        else:
            selected, similarity = min(eligible, key=lambda pair: (-pair[1], pair[0]["id"]))
            method = "tfidf_top1_cross_type_same_level_cosine_below_0.98"
        demo = inputs[selected["id"]]
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps({"query": demo["query"],
                                                    "table_data": demo["table_data"]}, ensure_ascii=False)},
            {"role": "assistant", "content": json.dumps({"echarts_option": refs[demo["id"]]["echarts_option"]},
                                                         ensure_ascii=False)},
            {"role": "user", "content": json.dumps({"query": target["query"],
                                                    "table_data": target["table_data"]}, ensure_ascii=False)},
        ]
        request_hash = client.request_identity(messages, DIRECT_OPTION_SCHEMA, max_tokens=MAX_TOKENS)[1]
        requests.append({"id": ident, "condition": condition, "request_hash": request_hash,
                         "demonstration_id": demo["id"], "retrieval_method": method,
                         "cosine": similarity, "eligible_count": len(eligible), "messages": messages})
    source_files = (TARGET / "inputs.jsonl", TARGET / "freeze.json", MASTER / "inputs.jsonl",
                    MASTER / "references.jsonl", MASTER / "manifest.jsonl", CONFIG, Path(__file__))
    manifest = {
        "protocol": "post_review_supplemental_v1", "condition": condition, "cases": len(targets),
        "target": "frozen_replication_240", "model": "Qwen3-4B-Q4_K_M", "temperature": 0,
        "max_tokens": MAX_TOKENS, "cosine_cutoff_exclusive": THRESHOLD,
        "heldout_reference_visible_to_model": False, "heldout_contract_visible_to_model": False,
        "minimum_eligible_demonstrations": candidates_min,
        "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): sha(path) for path in source_files},
        "requests": [{key: value for key, value in row.items() if key != "messages"} for row in requests],
    }
    return manifest, requests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest, requests = build_plan(args.condition)
    plan_path = OUT / f"{args.condition}_plan.json"
    serialized = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if plan_path.exists() and plan_path.read_text(encoding="utf-8") != serialized:
        raise ValueError("Frozen supplemental plan changed")
    if not plan_path.exists():
        plan_path.write_text(serialized, encoding="utf-8")
    output = OUT / f"qwen_{args.condition}.jsonl"
    prior = {row["id"]: row for row in read_jsonl(output)} if output.exists() else {}
    expected = {row["id"]: row["request_hash"] for row in requests}
    if any(row.get("request_hash") != expected.get(ident) for ident, row in prior.items()):
        raise ValueError("Existing supplemental output does not match frozen requests")
    pending = [row for row in requests if row["id"] not in prior]
    print(json.dumps({"condition": args.condition, "cases": len(requests), "done": len(prior),
                      "pending": len(pending), "minimum_eligible": manifest["minimum_eligible_demonstrations"],
                      "dry_run": not args.execute}), flush=True)
    if not args.execute or not pending:
        return
    client = Client("qwen_local", CONFIG)
    client.preflight()
    local = threading.local()

    def run_one(item: dict) -> dict:
        if not hasattr(local, "client"):
            local.client = Client("qwen_local", CONFIG)
        result = {key: value for key, value in item.items() if key != "messages"}
        result.update(provider="qwen_local", status="model_error")
        try:
            response = local.client.complete(item["messages"], DIRECT_OPTION_SCHEMA,
                                             max_tokens=MAX_TOKENS)
            result.update(status="ok", response=response,
                          echarts_option=validate_option(response["parsed"]["echarts_option"]))
        except (LLMError, ValueError, KeyError) as error:
            result["error"] = str(error)
            if isinstance(error, LLMError) and error.diagnostic:
                result["diagnostic"] = error.diagnostic
        return result

    with output.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, item): item["id"] for item in pending}
        completed = len(prior)
        for future in as_completed(futures):
            row = future.result()
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            completed += 1
            print(json.dumps({"progress": completed, "total": len(requests),
                              "id": row["id"], "condition": args.condition,
                              "status": row["status"]}), flush=True)


if __name__ == "__main__":
    main()
