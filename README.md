# ECharts-Ladders-1500: ICASSP 2027 paper 14651 artifacts

These are the benchmark data, model outputs, scores, and evaluation code for ICASSP 2027 paper 14651. The release covers 1,500 ECharts requests and their reference options, request contracts, and construction-family splits. `source_sha256.json` identifies the source files used to prepare the release; `SHA256SUMS.txt` checks the published files. Model weights and the ECharts library are separate dependencies.

## Data and split

`data/inputs.jsonl` has `id`, natural-language `query`, and CSV `table_data`. `data/references.jsonl` has each reference `echarts_option` and `gold_signature`. `data/contracts.jsonl` has the request-conditioned `required_component_tokens`. `data/splits.jsonl` has chart type, construction-family ID, level L0–L4, and split. Each of 300 families contains five paired levels with one fixed table. Families never cross retrieval (36 families, 180 cases), validation (24, 120), and held-out test (240, 1,200). The replication subset is 48 complete test families (240 cases; four families per chart type).

The frozen family builders produced five levels for each construction family. The replication set uses the first four test-family IDs in lexical order within each chart type, selected before inference. Review flags are excluded from the release; the queries, tables, options, contracts, split IDs, and scores retain their original values. IDs align across files. Intervention demonstrations come from the 180 retrieval cases. `data/intervention_plans/` records each selection without held-out reference options or evaluator contracts.

## Outcomes and metrics

`results/qwen_full/` contains all 1,200 direct Qwen test outputs. Seven other directories contain the frozen 240-case runs for direct Qwen, Llama, Mistral, Type-shot-1, PD-RAG-1, unrestricted RAG-1, and Refine-1. Four post-review controls use the same cases: same-type/same-level unranked retrieval with cosine <0.98, cross-type/same-level top-TF–IDF retrieval with cosine <0.98, literal copying of an example option without a model call, and direct Grok 4.6 generation. Each directory contains `predictions.jsonl` and `scores.jsonl`. Predictions retain IDs, status, generated options, and coarse error categories. Provider response IDs, timestamps, machine paths, and raw response envelopes were removed; generated options and scores were not changed.

For each case, the v3 evaluator computes execution `E`, Core set F1 `S_c`, duplicate-aware Data multiset F1 `D`, and required-component satisfaction `S_r`. `ECF = E × (S_c + D + S_r)/3`. ACP is the conjunction of the four assessed checks (`E=1`, `S_c=1`, `D=1`, `S_r=1`); it does not certify every literal style value across every series. Scores are averaged by chart type, then across the twelve types. All full-test chart types contain 100 cases, so the type macro mean equals the case mean.

Run `analyze.py` to regenerate `reports/rebuttal_analysis.json` from the released files. The report gives execution-conditional ECF, adjacent-level token retention, new-token satisfaction, per-type ECF, retrieval similarity, and split checks. Token rates are micro-averaged and independent of rendering. Separate reports cover the supplemental controls and paired family-clustered intervals. `data/grok46_frozen_plan.json` records the 240 request hashes, model parameters, and cost ceiling set before the API run. The system prompt and JSON schema are in `src/run_local_model_validation_parallel.py`; the Grok client removes the Qwen-specific trailing `/no_think` marker. The budgeted request protocol is in `src/run_grok_rebuttal_budgeted.py`. `reports/human_aggregate_report.json` records two distinct correlations: ECF with the mean of three factor judgments, and ECF with binary overall correctness.

Two post-review diagnostics use the frozen results. `reports/nontruncated_qwen_report.json` covers the 118 complete test families with no length error at any level. Their chart-type macro ECF is 0.453 at L0 and 0.218 at L4, with a paired slope of -0.065 per level (95% CI [-0.085, -0.043]). Recompute it with `python src/analyze_nontruncated_families.py --bundle . --output <path>`. This subset is selected after generation to examine truncation; it is not a new test split. `reports/human_binary_auc_report.json` gives aggregate binary-correctness AUROC on the 120-item human packet: 0.793 for ECF (95% CI [0.701, 0.876]) and 0.717 for execution alone. Individual human labels are not part of the public bundle.

## Reproduce

From the bundle root, run `python verify.py` using Python 3.10 or newer. This checks file hashes, family isolation, case counts, and every released Core/Data/Component/ECF/ACP score against the included evaluator and the stored execution gate. Run `python analyze.py` to recompute original-run rebuttal diagnostics. The verifier uses only the Python standard library. The supplemental selection and scoring scripts in `src/` document the exact post-review method; their paths refer to the full research workspace, whereas `verify.py` runs directly in this release bundle.

For an independent execution spot check, install Node.js and Apache ECharts 6.0.0 from `package.json`, then run `python verify.py --rerender-sample 10`. This invokes the bundled SSR SVG execution checker. The only code change from the frozen evaluator is replacing a local absolute Node executable path with a `node` lookup on `PATH`; all scoring logic is identical. ECharts itself is a separate Apache-2.0 dependency.

The post-review controls are labeled supplemental throughout the release. Their demonstrations come from the 180-case retrieval split, use tables and construction families different from the targets, and were selected without test references or evaluator contracts. The literal-copy condition measures the score of the source option without a model call. The direct Grok condition uses neither a retrieval example nor a held-out reference or evaluator contract in its request.

## Supplemental author-response experiments

The matched-context output-cap run, length-matched neutral-context control, single-requirement validation probe, and L4 leave-one-bundle-out validation ablation are archived in [`supplement_20261210/`](supplement_20261210/README.md). Their released plans, sanitized predictions, unaltered score files, reports, and a standalone consistency checker support the additional results cited in the author response. Run `python supplement_20261210/verify.py` from this repository root.

## Licenses

Code in `src/`, `verify.py`, `analyze.py`, and `supplement_20261210/verify.py`: MIT (`LICENSE-CODE-MIT.txt`). Data, outputs, reports, metadata, and documentation including the supplemental directory: CC BY 4.0 (`LICENSE-DATA-CC-BY-4.0.txt`). Attribute Xuanfu Zhu and Junqiu Wei, *ECharts-Ladders-1500*, ICASSP 2027 paper 14651. License details: https://opensource.org/license/mit and https://creativecommons.org/licenses/by/4.0/legalcode.
