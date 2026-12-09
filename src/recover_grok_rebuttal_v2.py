"""Resume Grok replication with bounded, logged network retries.

The v1 frozen prompts and request hashes remain unchanged. V1 output and its
first-attempt archive remain untouched. Only transport/429 errors are retried;
model length and validation errors are final scored outcomes.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from llm_client import Client, LLMError
from llm_pipeline import validate_option
from run_grok_rebuttal_budgeted import (CONFIG, DIRECT_OPTION_SCHEMA, MAX_TOKENS, OUT,
                                        build_plan, cost_from_response)


SOURCE = OUT / "grok46_240.jsonl"
FINAL = OUT / "grok46_240_final.jsonl"
ATTEMPTS = OUT / "grok46_recovery_attempts.jsonl"
PRIOR_AUDIT = OUT / "transport_retry_audit.json"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def retryable(message: str) -> bool:
    return message.startswith("Provider transport/JSON failure:") or message.startswith("Provider HTTP 429;")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--budget-usd", type=float, default=20.0)
    parser.add_argument("--max-network-attempts", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if not 0 < args.budget_usd <= 20:
        raise ValueError("User-authorized cost cap is USD 20")
    manifest, expanded = build_plan()
    v1_plan = json.loads((OUT / "grok46_240_plan.json").read_text(encoding="utf-8"))
    if manifest != v1_plan:
        raise ValueError("Original frozen Grok request plan changed")
    expected = {row["id"]: row for row in manifest["requests"]}
    source = read_jsonl(SOURCE)
    assert len(source) == 53 and len({row["id"] for row in source}) == 53
    assert sum(row["status"] != "ok" for row in source) == 1
    assert retryable(next(row["error"] for row in source if row["status"] != "ok"))
    first_audit = json.loads(PRIOR_AUDIT.read_text(encoding="utf-8"))
    prior_attempts = read_jsonl(ATTEMPTS) if ATTEMPTS.exists() else []
    original_spent = sum(float(row["budget_charge_usd"]) for row in source)
    original_spent += float(first_audit["first_attempt_budget_charge_usd"])
    recovery_spent = sum(float(row["budget_charge_usd"]) for row in prior_attempts)
    total_spent = original_spent + recovery_spent
    if not FINAL.exists():
        if not args.execute:
            print(json.dumps({"dry_run": True, "seeded_successes": 52,
                              "conservative_spent_usd": total_spent}), flush=True)
            return
        seeded = [row for row in source if row["status"] == "ok"]
        FINAL.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in seeded),
                         encoding="utf-8")
    final_rows = read_jsonl(FINAL)
    final = {row["id"]: row for row in final_rows}
    if len(final) != len(final_rows) or any(row["request_hash"] != expected[ident]["request_hash"]
                                         for ident, row in final.items()):
        raise ValueError("Recovery output contains duplicate or mismatched request")
    print(json.dumps({"dry_run": not args.execute, "completed": len(final), "total": 240,
                      "conservative_spent_usd": total_spent,
                      "budget_usd": args.budget_usd}), flush=True)
    if not args.execute:
        return
    client = Client("closed_xai", CONFIG)
    client.preflight()
    attempts_by_id: dict[str, int] = {}
    for row in prior_attempts:
        attempts_by_id[row["id"]] = attempts_by_id.get(row["id"], 0) + 1
    for record, messages in expanded:
        ident = record["id"]
        if ident in final:
            continue
        ceiling = expected[ident]["max_cost_usd"]
        while attempts_by_id.get(ident, 0) < args.max_network_attempts:
            if total_spent + ceiling > args.budget_usd:
                print(json.dumps({"stopped": "budget_reserve", "done": len(final),
                                  "conservative_spent_usd": total_spent}), flush=True)
                return
            attempt_no = attempts_by_id.get(ident, 0) + 1
            result = {"id": ident, "condition": "grok46_direct_post_review",
                      "provider": "closed_xai", "request_hash": expected[ident]["request_hash"],
                      "status": "model_error"}
            try:
                response = client.complete(messages, DIRECT_OPTION_SCHEMA, max_tokens=MAX_TOKENS)
                result.update(status="ok", response=response,
                              echarts_option=validate_option(response["parsed"]["echarts_option"]))
                charge = cost_from_response(response, ceiling)
            except (LLMError, ValueError, KeyError) as error:
                result["error"] = str(error)
                if isinstance(error, LLMError) and error.diagnostic:
                    result["diagnostic"] = error.diagnostic
                charge = ceiling
            result["budget_charge_usd"] = charge
            total_spent += charge
            attempts_by_id[ident] = attempt_no
            with ATTEMPTS.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"id": ident, "attempt": attempt_no,
                                         "status": result["status"],
                                         "error": result.get("error"),
                                         "budget_charge_usd": charge}, ensure_ascii=False) + "\n")
            print(json.dumps({"id": ident, "attempt": attempt_no,
                              "status": result["status"], "completed": len(final),
                              "conservative_spent_usd": round(total_spent, 4)}), flush=True)
            if result["status"] == "ok" or not retryable(result.get("error", "")):
                with FINAL.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                final[ident] = result
                break
            if attempt_no < args.max_network_attempts:
                time.sleep(8)
        if ident not in final:
            print(json.dumps({"stopped": "repeated_network_failure", "id": ident,
                              "completed": len(final)}), flush=True)
            return
    print(json.dumps({"complete": len(final) == 240, "completed": len(final),
                      "conservative_spent_usd": total_spent}), flush=True)


if __name__ == "__main__":
    main()
