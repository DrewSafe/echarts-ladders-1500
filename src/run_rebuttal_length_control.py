"""Post-review neutral-context control matched to one-example prompt lengths.

The 240 model-visible targets and original one-example selections are frozen.
The prior user/assistant messages are replaced by non-chart prose with exactly
the same raw Qwen token counts in each role. Test references and contracts are
never read while constructing requests or during inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from llm_client import Client, LLMError
from llm_pipeline import validate_option
from run_ladder_interventions import SYSTEM
from run_local_model_validation_parallel import DIRECT_OPTION_SCHEMA

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data/complex_echarts_ladder_replication_v2"
EXAMPLE_PLAN = ROOT / "results/rebuttal_controls_v1/same_type_level_unranked_pd_plan.json"
CONFIG = ROOT / "configs/models_multimodel_greedy.json"
OUT = ROOT / "results/rebuttal_extra_v1"
MAX_TOKENS = 4096
USER_PASSAGE = ("A garden path curves through trees beside a quiet pond. "
                "In spring the trees bloom, and visitors rest near the old stone fountain. ")
ASSISTANT_PASSAGE = ("The path runs past a small garden gate toward the pond. "
                     "The water reflects the trees, while the fountain stands among flowers. ")


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_selected(path: Path, selected_ids: set[str]) -> dict[str, dict]:
    """Parse only selected retrieval records from the shared JSONL source."""
    found = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            prefix = re.match(r'^\{"id":"([^"]+)"', line)
            if prefix and prefix.group(1) in selected_ids:
                row = json.loads(line)
                found[row["id"]] = row
    if set(found) != selected_ids:
        raise ValueError(f"Selected retrieval records missing in {path}")
    return found


def token_count(text: str) -> int:
    request = urllib.request.Request("http://127.0.0.1:8017/tokenize",
                                     data=json.dumps({"content": text}).encode(),
                                     headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=15) as response:
        return len(json.load(response)["tokens"])


def fill_to_tokens(target: int, passage: str) -> str:
    if target < 1:
        raise ValueError("Expected positive demonstration length")
    unit = passage.strip()
    if token_count(unit) > target:
        unit = "Garden path."
    lo, hi = 0, max(1, target // max(1, token_count(unit)) + 2)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if token_count((unit + " ") * mid) <= target:
            lo = mid
        else:
            hi = mid
    text = ((unit + " ") * lo).strip()
    current = token_count(text) if text else 0
    if current > target:
        raise AssertionError("Neutral context exceeded target length")
    text = (text + " " if text else "") + " ".join(["audit"] * (target - current))
    if token_count(text) != target:
        raise AssertionError("Could not match Qwen token count exactly")
    return text


def build_plan() -> tuple[dict, list[dict]]:
    freeze = json.loads((TARGET / "freeze.json").read_text(encoding="utf-8"))
    for name, digest in freeze["sha256"].items():
        if sha(TARGET / name) != digest:
            raise ValueError(f"Frozen target changed: {name}")
    targets = {r["id"]: r for r in read(TARGET / "inputs.jsonl")}
    if len(targets) != 240 or any(set(row) != {"id", "query", "table_data"} for row in targets.values()):
        raise ValueError("Expected 240 public-only held-out targets")
    example_plan = json.loads(EXAMPLE_PLAN.read_text(encoding="utf-8"))
    examples = {r["id"]: r for r in example_plan["requests"]}
    if set(examples) != set(targets):
        raise ValueError("Example plan and target IDs differ")
    demo_ids = {row["demonstration_id"] for row in examples.values()}
    master = ROOT / "data/echarts_complexity_ladders_v2"
    retrieval_ids = {r["id"] for r in read(master / "manifest.jsonl") if r["planned_split"] == "retrieval"}
    if not demo_ids <= retrieval_ids:
        raise ValueError("A demonstration is outside the retrieval split")
    demo_inputs = read_selected(master / "inputs.jsonl", demo_ids)
    demo_refs = read_selected(master / "references.jsonl", demo_ids)
    client = Client("qwen_local", CONFIG)
    requests = []
    for ident, target in targets.items():
        original = examples[ident]["messages"] if "messages" in examples[ident] else None
        if original is None:
            # The frozen plan stores IDs and hashes; reconstruct only the
            # selected retrieval example, never any held-out reference.
            demo_id = examples[ident]["demonstration_id"]
            original_user = json.dumps({"query": demo_inputs[demo_id]["query"],
                                        "table_data": demo_inputs[demo_id]["table_data"]}, ensure_ascii=False)
            original_assistant = json.dumps({"echarts_option": demo_refs[demo_id]["echarts_option"]}, ensure_ascii=False)
        else:
            original_user, original_assistant = original[1]["content"], original[2]["content"]
        user_tokens, assistant_tokens = token_count(original_user), token_count(original_assistant)
        neutral_user = fill_to_tokens(user_tokens, USER_PASSAGE)
        neutral_assistant = fill_to_tokens(assistant_tokens, ASSISTANT_PASSAGE)
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": neutral_user},
            {"role": "assistant", "content": neutral_assistant},
            {"role": "user", "content": json.dumps({"query": target["query"],
                                                     "table_data": target["table_data"]}, ensure_ascii=False)},
        ]
        request_hash = client.request_identity(messages, DIRECT_OPTION_SCHEMA, max_tokens=MAX_TOKENS)[1]
        requests.append({"id": ident, "demonstration_length_source": examples[ident]["demonstration_id"],
                         "original_user_tokens": user_tokens, "original_assistant_tokens": assistant_tokens,
                         "neutral_user_tokens": token_count(neutral_user),
                         "neutral_assistant_tokens": token_count(neutral_assistant),
                         "request_hash": request_hash, "messages": messages})
    manifest = {"status": "post_review_supplemental", "condition": "neutral_length_matched_v2",
                "cases": 240, "model": "Qwen3-4B-Q4_K_M", "temperature": 0,
                "max_tokens": MAX_TOKENS, "source_condition": "same_type_level_unranked_pd",
                "role_structure_matched": True, "raw_qwen_tokens_matched_per_role": True,
                "neutral_context_contains_chart_example": False,
                "heldout_reference_visible_to_model": False, "heldout_contract_visible_to_model": False,
                "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): sha(path)
                                  for path in (TARGET / "inputs.jsonl", TARGET / "freeze.json", EXAMPLE_PLAN, CONFIG)},
                "requests": requests}
    return manifest, requests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plan_path = OUT / "neutral_length_matched_v2_plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        for relative, digest in plan["source_sha256"].items():
            if sha(ROOT / relative) != digest:
                raise ValueError(f"Frozen length-control source changed: {relative}")
        requests = plan["requests"]
    else:
        plan, requests = build_plan()
        serialized = json.dumps(plan, ensure_ascii=False, separators=(",", ":")) + "\n"
        plan_path.write_text(serialized, encoding="utf-8")
    if len(requests) != 240 or len({row["id"] for row in requests}) != 240:
        raise ValueError("Frozen length-control plan must contain 240 unique requests")
    if any(row["original_user_tokens"] != row["neutral_user_tokens"] or
           row["original_assistant_tokens"] != row["neutral_assistant_tokens"] for row in requests):
        raise ValueError("Frozen plan has a token-length mismatch")
    output = OUT / "qwen_neutral_length_matched_v2.jsonl"
    prior = {row["id"]: row for row in read(output)} if output.exists() else {}
    expected = {row["id"]: row["request_hash"] for row in requests}
    if any(row.get("request_hash") != expected.get(ident) for ident, row in prior.items()):
        raise ValueError("Existing output request hash differs")
    pending = [row for row in requests if row["id"] not in prior]
    print(json.dumps({"condition": "neutral_length_matched_v2", "cases": len(requests),
                      "done": len(prior), "pending": len(pending), "dry_run": not args.execute}), flush=True)
    if not args.execute or not pending:
        return
    client = Client("qwen_local", CONFIG)
    client.preflight()
    local = threading.local()

    def run_one(item: dict) -> dict:
        if not hasattr(local, "client"):
            local.client = Client("qwen_local", CONFIG)
        result = {key: value for key, value in item.items() if key != "messages"}
        result.update(provider="qwen_local", condition="neutral_length_matched_v2", status="model_error")
        try:
            response = local.client.complete(item["messages"], DIRECT_OPTION_SCHEMA, max_tokens=MAX_TOKENS)
            result.update(status="ok", response=response,
                          echarts_option=validate_option(response["parsed"]["echarts_option"]))
        except (LLMError, ValueError, KeyError) as error:
            result["error"] = str(error)
            if isinstance(error, LLMError) and error.diagnostic:
                result["diagnostic"] = error.diagnostic
        return result

    with output.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, item): item["id"] for item in pending}
        done = len(prior)
        for future in as_completed(futures):
            row = future.result()
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            done += 1
            print(json.dumps({"progress": done, "total": len(requests), "id": row["id"],
                              "status": row["status"]}), flush=True)


if __name__ == "__main__":
    main()
