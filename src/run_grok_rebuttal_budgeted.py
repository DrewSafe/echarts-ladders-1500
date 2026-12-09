"""Budget-capped post-review Grok 4.6 replication on frozen 240 cases.

No reference, contract, or score enters a model request. This is supplemental
and does not alter the original held-out experiment or its paper artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from llm_client import Client, LLMError
from llm_pipeline import validate_option
from run_local_model_validation_parallel import DIRECT_OPTION_SCHEMA, direct_generation_messages


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data/complex_echarts_ladder_replication_v2"
CONFIG = ROOT / "configs/models.json"
OUT = ROOT / "results/rebuttal_grok46_v1"
PLAN = OUT / "grok46_240_plan.json"
OUTPUT = OUT / "grok46_240.jsonl"
MAX_TOKENS = 4096
INPUT_USD_PER_M = 2.0
OUTPUT_USD_PER_M = 6.0


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_plan() -> tuple[dict, list[tuple[dict, list[dict]]]]:
    records = read_jsonl(TARGET / "inputs.jsonl")
    assert len(records) == len({row["id"] for row in records}) == 240
    assert all(set(row) == {"id", "query", "table_data"} for row in records)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))["providers"]["closed_xai"]
    assert config["model"] == "grok-4.6" and config["base_url"] == "https://api.x.ai/v1"
    assert config["temperature"] == 0 and config["extra_body"] == {"reasoning_effort": "low"}
    assert config["max_tokens_field"] == "max_tokens"
    client = Client("closed_xai", CONFIG)
    plan = []
    expanded = []
    for record in records:
        messages = direct_generation_messages(record)
        request_hash = client.request_identity(messages, DIRECT_OPTION_SCHEMA,
                                               max_tokens=MAX_TOKENS)[1]
        # UTF-8 bytes conservatively dominate ordinary text token counts; add
        # 1,000 tokens for framing/schema overhead before computing cost reserve.
        prompt_token_ceiling = len(json.dumps(messages, ensure_ascii=False).encode("utf-8")) + 1000
        max_cost = (prompt_token_ceiling * INPUT_USD_PER_M + MAX_TOKENS * OUTPUT_USD_PER_M) / 1e6
        plan.append({"id": record["id"], "request_hash": request_hash,
                     "prompt_token_ceiling": prompt_token_ceiling, "max_cost_usd": max_cost})
        expanded.append((record, messages))
    source_files = (TARGET / "inputs.jsonl", TARGET / "freeze.json", CONFIG, Path(__file__))
    manifest = {
        "protocol": "post_review_grok46_replication_v1", "cases": 240,
        "model": "grok-4.6", "endpoint": "https://api.x.ai/v1", "temperature": 0,
        "reasoning_effort": "low", "max_tokens": MAX_TOKENS,
        "pricing_checked_utc_date": "2026-12-02",
        "pricing_source": "https://docs.x.ai/developers/pricing",
        "conservative_input_usd_per_m": INPUT_USD_PER_M,
        "output_usd_per_m": OUTPUT_USD_PER_M,
        "planned_cost_ceiling_usd": sum(row["max_cost_usd"] for row in plan),
        "heldout_reference_visible_to_model": False, "heldout_contract_visible_to_model": False,
        "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): sha(path)
                          for path in source_files},
        "requests": plan,
    }
    return manifest, expanded


def cost_from_response(response: dict, ceiling: float) -> float:
    usage = response.get("usage") if isinstance(response, dict) else None
    if not isinstance(usage, dict):
        return ceiling
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if not isinstance(prompt, int) or not isinstance(completion, int):
        return ceiling
    if completion > MAX_TOKENS:
        raise LLMError("Provider usage exceeds configured output cap; stop budgeted run")
    return (prompt * INPUT_USD_PER_M + completion * OUTPUT_USD_PER_M) / 1e6


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--limit", type=int, choices=range(1, 241), default=240)
    parser.add_argument("--budget-usd", type=float, default=20.0)
    args = parser.parse_args()
    if not 0 < args.budget_usd <= 20:
        raise ValueError("User-authorized Grok budget is at most USD 20")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest, expanded = build_plan()
    serialized = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if PLAN.exists() and PLAN.read_text(encoding="utf-8") != serialized:
        raise ValueError("Frozen Grok plan changed")
    if not PLAN.exists():
        PLAN.write_text(serialized, encoding="utf-8")
    prior_rows = read_jsonl(OUTPUT) if OUTPUT.exists() else []
    prior = {row["id"]: row for row in prior_rows}
    if len(prior) != len(prior_rows):
        raise ValueError("Duplicate Grok output IDs")
    expected = {row["id"]: row for row in manifest["requests"]}
    assert all(row.get("request_hash") == expected[ident]["request_hash"] for ident, row in prior.items())
    spent = sum(float(row["budget_charge_usd"]) for row in prior.values())
    upper_all = manifest["planned_cost_ceiling_usd"]
    print(json.dumps({"dry_run": not args.execute, "cases": 240, "done": len(prior),
                      "limit": args.limit, "budget_usd": args.budget_usd,
                      "worst_case_full_run_usd": upper_all, "conservative_spent_usd": spent}), flush=True)
    if not args.execute:
        return
    client = Client("closed_xai", CONFIG)
    client.preflight()
    for record, messages in expanded[:args.limit]:
        ident = record["id"]
        if ident in prior:
            continue
        ceiling = expected[ident]["max_cost_usd"]
        if spent + ceiling > args.budget_usd:
            print(json.dumps({"stopped": "budget_reserve", "done": len(prior),
                              "conservative_spent_usd": spent}), flush=True)
            break
        row = {"id": ident, "condition": "grok46_direct_post_review",
               "provider": "closed_xai", "request_hash": expected[ident]["request_hash"],
               "status": "model_error"}
        try:
            response = client.complete(messages, DIRECT_OPTION_SCHEMA, max_tokens=MAX_TOKENS)
            row.update(status="ok", response=response,
                       echarts_option=validate_option(response["parsed"]["echarts_option"]))
            row["budget_charge_usd"] = cost_from_response(response, ceiling)
        except (LLMError, ValueError, KeyError) as error:
            row["error"] = str(error)
            if isinstance(error, LLMError) and error.diagnostic:
                row["diagnostic"] = error.diagnostic
            row["budget_charge_usd"] = ceiling
        spent += row["budget_charge_usd"]
        with OUTPUT.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        prior[ident] = row
        print(json.dumps({"progress": len(prior), "total": args.limit,
                          "id": ident, "status": row["status"],
                          "conservative_spent_usd": round(spent, 4)}), flush=True)
        # Capacity or transport faults signal an external blocker; avoid
        # charging through hundreds of likely failures.
        if row["status"] != "ok" and ("Provider HTTP 429" in row["error"] or
                                      "Provider transport/JSON failure" in row["error"]):
            print(json.dumps({"stopped": "provider_capacity_or_transport", "done": len(prior)}), flush=True)
            break


if __name__ == "__main__":
    main()
