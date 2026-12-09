# ICASSP 2027 paper 14651: post-review experimental evidence

Status: local supplemental analyses; the submitted paper and original frozen experiments are unchanged. All conditions below use the same 240 held-out cases (48 complete families, four per chart type) and the frozen v3 evaluator. Model errors remain scored as failures.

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

The same-type/same-level unranked control uses an exact chart-type and level match, excludes cosine >=0.98, and selects by deterministic hash without query ranking. It produced 239 valid options and one length error. It exceeds original PD-RAG-1 by **0.020 ECF** (paired, chart-type-stratified family-bootstrap 95% CI **[0.014, 0.025]**). Therefore the PD-RAG-1 gain cannot be attributed to lexical ranking alone. The generated condition exceeds literal option copying by **0.203 ECF** (95% CI **[0.191, 0.212]**) and **0.592 Data F1** (95% CI **[0.576, 0.610]**). None of its 240 generated options exactly equals its selected demonstration option; 69 equal the held-out reference option exactly. Copy ACP is zero, compared with 0.763 for model generation. These checks support target-data rebinding, while allowing construction-pattern transfer.

Cross-type retrieval improves over direct Qwen by **0.121 ECF** (95% CI **[0.094, 0.150]**) but stays below the same-type control. It produced 226 valid options, ten length errors, and four option-validation errors. Its selected examples have mean TF-IDF cosine **0.279**, versus **0.917** for the same-type control. The type and similarity changes are confounded; the difference is not a causal estimate of chart type alone.

All new demonstrations come from the 180-case retrieval split, which has zero construction-family overlap with the 240 test families. All 240 source tables differ from their targets. Excluding near-identical request text and separating families does not remove shared chart schemas or construction patterns; the benchmark explicitly probes whether that context can shift the fidelity frontier. The post-review controls do not alter original 1,200-case or 240-case scores.

## Proprietary-model replication

Grok 4.6 direct generation produced 240/240 schema-valid options under the same 4,096-output-token cap and original direct JSON schema. All 240 IDs and request hashes match the plan frozen before inference (`results/rebuttal_grok46_v1/grok46_240_plan.json`), and all outputs were scored by the original v3 evaluator. Mean ECF is **0.885**, versus **0.387** for direct Qwen on the same cases: paired gain **0.498** (95% CI **[0.476, 0.521]**). The within-family ECF slope is **-0.014** per level (95% CI **[-0.019, -0.007]**), compared with **-0.095** for direct Qwen. Grok's assessed-conjunction pass rate falls from **0.479 at L0** to **0.042 at L4**. This demonstrates a shifted, still measurable requirement frontier with a stronger proprietary model; it is a post-review replication, not part of the submitted three-model result.

The budgeted API run incurred a conservative **USD 1.342** charge including three logged TLS transport failures (each charged at a full-call reserve) and their successful bounded retries, below the author-approved USD 20 ceiling. Provider-reported usage totals 381,136 input and 82,364 output tokens for the 240 successful responses. The charge is a conservative usage calculation, not an invoice. No raw credentials are written to the outputs.
