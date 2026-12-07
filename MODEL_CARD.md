# Model card: SLM for clinical abbreviation disambiguation + plain-language rewrite
**Base model:** Qwen/Qwen2.5-1.5B-Instruct (QLoRA 4-bit NF4, LoRA r=32, alpha=64, all linear layers). Two adapters: `ckpt_best` (Task 1) and `ckpt_task2` (Task 2).
**Data:** MeDAL (official train/valid/test; item set: 2-10 candidates per abbreviation, up to 10 options, min count 5); 30480 training items; synthetic Indian-shorthand items: 480. Task 2: MTSamples discharge/instruction-like notes rewritten by teacher Qwen/Qwen2.5-7B-Instruct, filtered by scripts. See DATA_SOURCES.md for licences.
## Measured results (my own runs; see reports/results.json)
| Set | Closed accuracy | Open-world accuracy |
|---|---|---|
| MeDAL test, 1 option order | 0.9008 | 0.8619 |
| MeDAL test, avg of 3 orders | 0.9056 | 0.8665 |
| Own Indian clinical set (n=100) | 0.99 | 0.99 |
Selective prediction (test): coverage at >=90% precision = 0.9292.
Efficiency: peak GPU memory (4-bit inference) 2.49057024 GB; merged fp16 vs 4-bit accuracy 0.81 vs 0.82; CPU 77.85709602961464 prompt tokens/s on Model name:                              Intel(R) Xeon(R) CPU @ 2.00GHz.
Task 2 held-out: {"English": {"n": 18, "factual_consistency_rate": 0.556, "omission_rate": 0.611, "fk_grade_source": 10.36, "fk_grade_rewrite": 9.34}, "Hindi": {"n": 18, "factual_consistency_rate": 0.167, "omission_rate": 0.667, "PROXY_words_per_sentence": 11.98, "PROXY_chars_per_word": 5.24}}. Red-team results: reports/red_team_results.csv.
## Failure modes
* Only answers among the supplied options; if the right meaning is not offered it will be wrong (see coverage in reports/results.json).
* Lower accuracy on Indian clinical shorthand than on MeDAL (MeDAL is PubMed text).
* Rewrites can still drop an instruction, add a fact, or mishandle Hindi; the automatic checks are proxies. See the red-team failures listed in the report.
## What NOT to use it for
Not a medical device. Do not use it to decide treatment, doses, or to answer patient medical questions. Every output must be checked by a clinician; low-confidence answers must go to a human.
