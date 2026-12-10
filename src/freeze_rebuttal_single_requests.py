"""Freeze Qwen request hashes for validation-only single-obligation probes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from llm_client import Client
from run_local_model_validation_parallel import DIRECT_OPTION_SCHEMA, direct_generation_messages

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rebuttal_single_requirements_v2"
CONFIG = ROOT / "configs/models_multimodel_greedy.json"
OUT = ROOT / "results/rebuttal_extra_v1/single_request_plan_v2.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    freeze = json.loads((DATA / "freeze.json").read_text(encoding="utf-8"))
    for name, digest in freeze["sha256"].items():
        if sha(DATA / name) != digest:
            raise ValueError(f"Single-requirement package changed: {name}")
    rows = [json.loads(line) for line in (DATA / "inputs.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != freeze["cases"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Single-requirement IDs changed")
    client = Client("qwen_local", CONFIG)
    plan = {"status": "post_review_supplemental_validation_only", "cases": len(rows),
            "model": "Qwen3-4B-Q4_K_M", "temperature": 0, "max_tokens": 4096,
            "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): sha(path)
                              for path in (DATA / "freeze.json", DATA / "inputs.jsonl", CONFIG)},
            "requests": [{"id": row["id"], "request_hash": client.request_identity(
                direct_generation_messages(row), DIRECT_OPTION_SCHEMA, max_tokens=4096)[1]}
                for row in rows]}
    serialized = json.dumps(plan, ensure_ascii=False, indent=2) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and OUT.read_text(encoding="utf-8") != serialized:
        raise ValueError("Frozen request plan differs")
    if not OUT.exists():
        OUT.write_text(serialized, encoding="utf-8")
    print(json.dumps({"cases": len(rows), "plan_sha256": sha(OUT)}))


if __name__ == "__main__":
    main()
