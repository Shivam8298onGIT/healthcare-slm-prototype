# Model card: 3B SLM for clinical abbreviation expansion + plain-language rewrite
**Base model:** Qwen/Qwen2.5-3B-Instruct. Task 1 uses QLoRA 4-bit NF4 with a LoRA adapter. Task 2 uses the pretrained base model with a rule-based input/output screening guard; there is no Task 2 adapter.
**Task 1:** given a medical abbreviation marked in its context, the model WRITES the expansion (no answer options are shown to it).
**Indian test-set caveat:** 100 items are included, but 51 are AI-assisted drafts and must be manually verified before their scores are treated as validated. **Data:** MeDAL official train/valid/test (abbreviations with 2-10 meanings after cleaning, min count 5); 30480 training items (incl. 480 synthetic Indian-shorthand items). Task 2: MTSamples held-out discharge/instruction-like notes rewritten by the pretrained base model with input/output rule screening; all candidate outputs require qualified human review. See DATA_SOURCES.md for licences.
**Training hardware:** 2 x Tesla T4, effective batch 32, fp16, gradient checkpointing.
## Measured results (my own runs; see reports/results.json)
| Set | Exact match (open-world) | Exact match (in-candidate items) | Hallucination rate | Omission rate | Candidate-ranking acc (closed) |
|---|---|---|---|---|---|
| MeDAL test | 0.6926 | 0.7156 | 0.2281 | 0.0004 | 0.8954 |
| Own Indian clinical set (n=100) | 0.68 | 0.68 | 0.3 | 0.0 | 0.93 |
Selective prediction (threshold chosen on validation, applied to test): {"overall_em_open_world": 0.6926, "p90": {"threshold_from_val": 0.6949, "test_coverage": 0.6063, "test_precision": 0.8983}, "p95": {"threshold_from_val": 0.8653, "test_coverage": 0.4438, "test_precision": 0.9425}}
Efficiency: peak GPU memory (4-bit inference, batch 1, one GPU) 2.41111552 GB; merged fp16 vs 4-bit exact match 0.62 vs 0.61; CPU 0.6314915199538325 generated tokens/s on Model name:                              Intel(R) Xeon(R) CPU @ 2.00GHz.
Task 2 guarded-inference summary: {"English": {"n": 18, "candidate_rate_after_rule_guard": 0.0, "fallback_or_block_rate": 1.0, "human_review_required": true}, "Hindi": {"n": 18, "candidate_rate_after_rule_guard": 0.167, "fallback_or_block_rate": 0.833, "human_review_required": true}}. Guard red-team results: reports/red_team_results.csv.
## Failure modes
* It can write a plausible but wrong expansion (hallucination rate above) or the wrong meaning of a real abbreviation (ambiguity).
* Lower accuracy on Indian clinical shorthand than on MeDAL (MeDAL is PubMed text, not clinic notes).
* Task 2 rule checks cannot prove semantic fidelity; rewrites can still omit instructions or alter meaning. Every output requires qualified human review. See the guard red-team results.
## What NOT to use it for
Not a medical device. Do not use it to decide treatment or doses, or to answer patient medical questions. Every output must be checked by a clinician; low-confidence answers must go to a human.
