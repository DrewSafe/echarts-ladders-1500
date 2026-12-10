# ICASSP rebuttal supplemental experiments (2026-12-10)

This file records local Qwen3-4B experiments after the submitted rebuttal. The paper, frozen held-out package, and original v3 evaluator were not edited during these experiments. All failures are retained in the denominators. The 240-case conditions use the existing 48-family replication package; the requirement probes use validation families only.

## 1. Output-token cap: 4096 versus 8192

The new 4096 and 8192 calls used the same local server with two 10,240-token slots. Their API requests matched apart from `max_tokens`. Both covered the exact frozen 240 IDs. The original 4096 run is shown as a historical comparison because it used a different server context.

| Condition | Valid model outputs | Length errors | ECF | Mean within-family ECF slope |
| --- | ---: | ---: | ---: | ---: |
| Original 4096, historical | 210/240 | 23 | 0.3873 | −0.0954 |
| Fresh 4096, matched context | 194/240 | 37 | 0.3563 | −0.0972 |
| 8192, matched context | 202/240 | 32 | 0.3755 | −0.1070 |

The paired ECF change from matched-context 4096 to 8192 is **+0.0192**, 95% chart-type-stratified family-bootstrap interval **[−0.0114, +0.0546]**. The 8192 slope has interval **[−0.1224, −0.0913]**. Seventeen matched-baseline length errors were rescued, while some other samples newly reached the 8192 limit. The larger cap changes individual outputs but does not remove the measured decline across L0–L4. The ECF increase is not established beyond the interval's uncertainty. The historical 4096 ECF was 0.3873, higher than both new runs; it is not the primary cap comparison.

## 2. Length-matched neutral context

On the same 240 target IDs, the model saw the same system prompt, four-message role pattern, final target request, JSON schema, model settings, and 4096 output cap as the prior one-example control. Ordinary garden prose replaced both example messages. The local tokenizer matched each replaced message's raw token count exactly. For all **203 cases where both runs returned usage counts**, the provider reported exactly equal total prompt tokens.

| Condition | Valid model outputs | ECF |
| --- | ---: | ---: |
| Direct, no example | 210/240 | 0.3873 |
| Neutral, same-length context | 204/240 | 0.3512 |
| Real same-type, same-level example, unranked and similarity <0.98 | 239/240 | 0.9708 |

The real-example minus neutral-context paired ECF difference is **+0.6196**, 95% interval **[+0.5953, +0.6455]**. Neutral minus direct is **−0.0361**, interval **[−0.0628, −0.0087]**. Input length and role structure alone therefore do not account for the observed example effect. The real-example run is an earlier frozen supplemental run; server context was not recorded as matched to this new neutral run. The content gap is much larger than the observed fresh-versus-original direct-run difference of 0.0311 ECF, but that comparison does not formally isolate every server-context effect.

## 3. One requirement added to a validation L0 chart

This is a **single-requirement addition probe**, not a leave-one-out removal from L4. It covers 24 validation L0 families across 12 chart types: 24 baseline prompts and 366 variants, each adding one obligation while retaining its source table and chart topology. All 390 gold options execute and receive ECF 1.0. Fresh baseline ECF scores reproduce the 24 original validation scores exactly. Model generation returned 358 valid options and 32 failures (16 length, 16 invalid series).

The table counts valid options that satisfy the added obligation; failures remain in each denominator. The equivalence audit recognizes declared color aliases, common sans-serif font names, and valid ARIA encodings in addition to the strict checker. It does not claim to cover every ECharts-equivalent construction.

| Added obligation | Cases | Strict | Equivalence audit |
| --- | ---: | ---: | ---: |
| Labels on every series | 19 | 16 | 16 |
| Hide label overlap | 24 | 0 | 0 |
| White background | 24 | 0 | 15 |
| Sans-serif typography | 24 | 0 | 0 |
| Dark mark border | 24 | 0 | 5 |
| One-pixel mark border | 24 | 11 | 11 |
| Confined tooltip | 23 | 1 | 1 |
| Ascending-series tooltip order | 24 | 0 | 0 |
| Scroll legend | 24 | 2 | 2 |
| Horizontal legend | 24 | 19 | 19 |
| ARIA descriptions | 24 | 0 | 1 |
| ARIA decals | 24 | 0 | 0 |
| Restore control | 24 | 17 | 17 |
| Export-image control | 24 | 16 | 16 |
| Read-only data view | 24 | 0 | 0 |
| Inside zoom | 4 | 0 | 0 |
| Zoom slider | 4 | 0 | 0 |
| Pan and zoom (roam) | 4 | 0 | 0 |

Across 366 variants, 82 pass the strict checker and 103 pass the equivalence audit. The unchanged-L0-prediction control passes none of the added obligations. The frozen v3 contract adds no component token for the white-background or dark-border variants, so their obligation counts come from the explicit checker, not ECF. Some obligations have prerequisites (for example, overlap handling depends on visible labels); those rows are diagnostic and should not be presented as independent causal effects. The three zoom/roam rows have four cases each and should not be compared as if they had the same precision as 24-case rows.

## 4. True L4 leave-one-bundle-out ablation

To complement the single-requirement addition probe, a separate frozen experiment uses 24 validation L4 families. Each family has five conditions: full L4 and L4 with one of the four cumulative requirement bundles removed. The source table, topology, and analytical intent remain fixed. All 120 gold options execute and score ECF 1.0 under their respective contracts. A fresh isolated cache was used for every model call, including full L4. All 120 IDs and successful request hashes match the frozen plan.

For each deletion, the control takes the **same freshly generated full-L4 option** and scores it against the reduced contract without regenerating it. This reveals the score change caused solely by changing assessed requirements.

| Condition | Assessed tokens removed, 24 cases | Valid outputs | Generated ECF | Unchanged full option under reduced contract | Generated minus unchanged, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full L4 | 0 | 14/24 | 0.127 | 0.127 | — |
| Remove L1 labels/overlap bundle | 47 | 15/24 | 0.160 | 0.127 | +0.033 [−0.049, +0.112] |
| Remove L2 style bundle | 48 | 18/24 | 0.314 | 0.129 | **+0.186 [ +0.038, +0.333 ]** |
| Remove L3 tooltip/legend bundle | 178 | 22/24 | 0.381 | 0.120 | **+0.261 [ +0.165, +0.354 ]** |
| Remove L4 accessibility/control bundle | 186 | 21/24 | 0.195 | 0.133 | +0.063 [−0.039, +0.164] |

Intervals use 4,000 chart-type-stratified family bootstrap draws. Removing L2 or L3 yields a clear gain beyond the mechanical contract change on this 24-family validation sample; effects for L1 and L4 are uncertain. These are **four level bundles**, not 18 independent atomic-property deletions. The result locates which coordinated requirement groups most affect this model's fidelity under the constructed ladder, without changing the held-out benchmark protocol.

## What this can support in a response

The length-matched control gives the clearest direct answer to the reviewer question about whether RAG gains arise from more context tokens. The cap rerun supports the narrower statement that doubling the output budget leaves a negative complexity-response slope; it does not establish a significant ECF improvement. The L4 leave-one-bundle-out result directly answers the request for ablation: deleting the L2 and L3 bundles improves model-generated ECF beyond a pure contract-rescoring control. The L0-plus-one probe separately shows which individual request obligations are reproduced under a declared exact-property check. Its addition design should be named accurately if cited.

## Reproducibility files

- Protocol: `protocol.md`.
- Token-cap plan and report: `results/highcap_plan.json`, `results/matched_context_4096_plan.json`, `results/highcap_report.json`.
- Length-control plan and report: `results/neutral_length_matched_v2_plan.json`, `results/neutral_length_matched_v2_report.json`.
- Single-requirement package and report: `data/rebuttal_single_requirements_v2/freeze.json`, `results/single_request_plan_v2.json`, `results/single_requirement_report.json`.
- L4 leaveout package and report: `data/rebuttal_l4_leaveout_v1/freeze.json`, `results/l4_leaveout_plan.json`, `results/l4_leaveout_report.json`.
- Raw predictions and v3 scores for all conditions are in `results/`.
