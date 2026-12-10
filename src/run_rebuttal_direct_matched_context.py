"""Fresh 4096-token Qwen control under the expanded 10240-token slot context."""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from llm_client import Client, LLMError
from llm_pipeline import validate_option
from run_local_model_validation_parallel import DIRECT_OPTION_SCHEMA, direct_generation_messages

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/complex_echarts_ladder_replication_v2"
CONFIG = ROOT / "configs/models_multimodel_greedy.json"
OUT = ROOT / "results/rebuttal_extra_v1"
PLAN = OUT / "matched_context_4096_plan.json"
OUTPUT = OUT / "qwen_direct_4096_matched_context.jsonl"
CACHE = OUT / "fresh_4096_cache"


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def server_props() -> tuple[str, int, int]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open("http://127.0.0.1:8017/props", timeout=5) as response:
        props = json.load(response)
    return (props.get("model_alias"), props["default_generation_settings"]["n_ctx"], props["total_slots"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    source_freeze = json.loads((DATA / "freeze.json").read_text(encoding="utf-8"))
    for name, digest in source_freeze["sha256"].items():
        if sha(DATA / name) != digest:
            raise ValueError(f"Frozen replication source changed: {name}")
    rows = read(DATA / "inputs.jsonl")
    if len(rows) != 240 or len({r["id"] for r in rows}) != 240 or any(set(r) != {"id", "query", "table_data"} for r in rows):
        raise ValueError("Expected exactly 240 public-only replication inputs")
    model, context, slots = server_props()
    if (model, context, slots) != ("Qwen3-4B-Q4_K_M", 10240, 2):
        raise ValueError("Matched-context control requires the 10240-token two-slot Qwen server")
    identity_client = Client("qwen_local", CONFIG, cache_dir=CACHE)
    requests = [{"id": row["id"], "request_hash": identity_client.request_identity(
        direct_generation_messages(row), DIRECT_OPTION_SCHEMA, max_tokens=4096)[1]}
        for row in rows]
    plan = {"status": "post_review_supplemental", "condition": "direct_4096_matched_context",
            "cases": 240, "model": model, "temperature": 0, "max_tokens": 4096,
            "server_slot_context": context, "server_slots": slots,
            "fresh_cache_not_original_4096_cache": True,
            "model_visible_fields": ["query", "table_data"],
            "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): sha(path)
                              for path in (DATA / "inputs.jsonl", DATA / "freeze.json", CONFIG)},
            "requests": requests}
    serialized = json.dumps(plan, ensure_ascii=False, indent=2) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists() and PLAN.read_text(encoding="utf-8") != serialized:
        raise ValueError("Matched-context plan differs")
    if not PLAN.exists():
        PLAN.write_text(serialized, encoding="utf-8")
    prior = {r["id"]: r for r in read(OUTPUT)} if OUTPUT.exists() else {}
    expected = {r["id"]: r["request_hash"] for r in requests}
    if any(r.get("request_hash") != expected.get(ident) for ident, r in prior.items()):
        raise ValueError("Existing matched-context output hash differs")
    pending = [r for r in rows if r["id"] not in prior]
    print(json.dumps({"condition": "direct_4096_matched_context", "cases": 240,
                      "done": len(prior), "pending": len(pending), "dry_run": not args.execute}), flush=True)
    if not args.execute or not pending:
        return
    identity_client.preflight()
    local = threading.local()

    def run_one(record: dict) -> dict:
        if not hasattr(local, "client"):
            local.client = Client("qwen_local", CONFIG, cache_dir=CACHE)
        ident = record["id"]
        result = {"id": ident, "condition": "direct_4096_matched_context", "provider": "qwen_local",
                  "request_hash": expected[ident], "status": "model_error"}
        try:
            response = local.client.complete(direct_generation_messages(record), DIRECT_OPTION_SCHEMA,
                                             max_tokens=4096)
            if response["request_hash"] != expected[ident]:
                raise LLMError("Request hash changed")
            result.update(status="ok", response=response,
                          echarts_option=validate_option(response["parsed"]["echarts_option"]))
        except (LLMError, ValueError, KeyError) as error:
            result["error"] = str(error)
            if isinstance(error, LLMError) and error.diagnostic:
                result["diagnostic"] = error.diagnostic
        return result

    with OUTPUT.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(run_one, record): record["id"] for record in pending}
        done = len(prior)
        for future in as_completed(futures):
            result = future.result()
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            done += 1
            print(json.dumps({"progress": done, "total": 240, "id": result["id"],
                              "status": result["status"]}), flush=True)


if __name__ == "__main__":
    main()
