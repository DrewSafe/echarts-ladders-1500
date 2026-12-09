# ICASSP 2027 paper 14651: post-review experimental evidence

These supplemental analyses use the frozen 240-case held-out subset: 48 complete families, four per chart type. Every condition uses the v3 evaluator, with model errors scored as failures. The original paper results are reported separately.

| Condition | ECF | Execution | Data F1 | ACP | Role |
|---|---:|---:|---:|---:|---|
| Direct Qwen | 0.387 | 0.654 | 0.403 | 0.000 | Original frozen baseline |
| Type-shot-1 Qwen | 0.775 | 0.888 | 0.841 | 0.171 | Original fixed L0 example |
| PD-RAG-1 Qwen | 0.951 | 0.996 | 0.951 | 0.542 | Original retrieval with cosine <0.98 |
| Unrestricted RAG-1 Qwen | 0.979 | 0.996 | 0.950 | 0.721 | Original retrieval; 185/240 selections have cosine >=0.98 |
| Same-type/same-level unranked Qwen | 0.971 | 0.996 | 0.933 | 0.763 | Post-review selection control |
| Cross-type/same-level TF-IDF Qwen | 0.509 | 0.733 | 0.359 | 0.104 | Post-review cross-type control |
| Literal demonstration option copy | 0.768 | 1.000 | 0.341 | 0.000 | Post-review no-model copy control |
| Grok 4.6 direct | 0.885 | 0.983 | 0.807 | 0.213 | Post-review proprietary-model replication |

The same-type/same-level unranked control matches chart type and level, excludes cosine >=0.98, and selects by deterministic hash without query ranking. It produced 239 valid options and one length error. Its ECF exceeds PD-RAG-1 by **0.020** (paired, chart-type-stratified family-bootstrap 95% CI **[0.014, 0.025]**), showing that lexical ranking is not required for the high score. Model generation exceeds literal option copying by **0.203 ECF** (95% CI **[0.191, 0.212]**) and **0.592 Data F1** (95% CI **[0.576, 0.610]**). None of the 240 generated options exactly matches its demonstration option; 69 exactly match the held-out reference option. Copy ACP is zero, compared with 0.763 after model generation. The model rebinds construction patterns to target data.

Cross-type retrieval exceeds direct Qwen by **0.121 ECF** (95% CI **[0.094, 0.150]**). It produced 226 valid options, ten length errors, and four option-validation errors. Its examples have mean TF-IDF cosine **0.279**, versus **0.917** for the same-type control. Because chart type and similarity change together, this comparison does not isolate the effect of chart type.

All demonstrations come from the 180-case retrieval split, with no construction-family overlap with the 240 test cases. Every source table differs from its target. Chart schemas and construction patterns can still transfer across families. The original 1,200-case and 240-case scores remain unchanged.

## Proprietary-model replication

Direct Grok 4.6 produced 240/240 schema-valid options under the original JSON schema and 4,096-output-token cap. All IDs and request hashes match the plan frozen before inference (`data/grok46_frozen_plan.json`); the v3 evaluator scored every output. Mean ECF is **0.885**, versus **0.387** for direct Qwen on the same cases: a paired gain of **0.498** (95% CI **[0.476, 0.521]**). The within-family ECF slope is **-0.014** per level (95% CI **[-0.019, -0.007]**), compared with **-0.095** for direct Qwen. Grok's assessed-conjunction pass rate is **0.479 at L0** and **0.042 at L4**. This result extends the direct-generation comparison to a stronger model; it is a post-review replication.

Provider-reported usage for the 240 successful responses totals 381,136 input and 82,364 output tokens. The budget record in `data/grok46_frozen_plan.json` specifies the run's cost ceiling.
