"""Freeze a post-review higher-output-cap run on the existing 240 public inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from llm_client import Client
from run_local_model_validation_parallel import DIRECT_OPTION_SCHEMA, direct_generation_messages

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "data/complex_echarts_ladder_replication_v2"
CONFIG = ROOT / "configs/models_multimodel_greedy.json"
OUT = ROOT / "results/rebuttal_extra_v1/highcap_plan.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    frozen = json.loads((PACKAGE / "freeze.json").read_text(encoding="utf-8"))
    for name, digest in frozen["sha256"].items():
        if sha(PACKAGE / name) != digest:
            raise ValueError(f"Frozen input changed: {name}")
    rows = [json.loads(line) for line in (PACKAGE / "inputs.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != 240 or len({row["id"] for row in rows}) != 240 or any(set(row) != {"id", "query", "table_data"} for row in rows):
        raise ValueError("Expected exactly 240 public-only replication inputs")
    client = Client("qwen_local", CONFIG)
    requests = [{"id": row["id"], "request_hash": client.request_identity(
        direct_generation_messages(row), DIRECT_OPTION_SCHEMA, max_tokens=8192)[1]}
        for row in rows]
    plan = {"status": "post_review_supplemental", "condition": "direct_qwen_8192",
            "cases": 240, "model": "Qwen3-4B-Q4_K_M", "temperature": 0,
            "max_tokens": 8192, "baseline_max_tokens": 4096,
            "model_visible_fields": ["query", "table_data"],
            "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): sha(path)
                              for path in (PACKAGE / "inputs.jsonl", PACKAGE / "freeze.json", CONFIG)},
            "requests": requests}
    serialized = json.dumps(plan, ensure_ascii=False, indent=2) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and OUT.read_text(encoding="utf-8") != serialized:
        raise ValueError("Existing high-cap plan differs")
    if not OUT.exists():
        OUT.write_text(serialized, encoding="utf-8")
    print(json.dumps({"plan": str(OUT), "cases": len(requests), "sha256": sha(OUT)}))


if __name__ == "__main__":
    main()
