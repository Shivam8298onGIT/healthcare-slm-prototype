# Numbers for the report (auto-generated from reports/results.json)

| key | EM open-world | EM in-cands | hallucination | omission | n |
|---|---|---|---|---|---|
| test::most_frequent_train | 0.3869 | 0.4043 | 0.0008 | 0.0019 | 4818 |
| test::tfidf_lr | 0.4664 | 0.4874 | 0.0006 | 0.0019 | 4818 |
| indian::most_frequent_train | 0.23 | 0.23 | 0.16 | 0.6 | 100 |
| indian::tfidf_lr | 0.24 | 0.24 | 0.15 | 0.6 | 100 |
| val::most_frequent_train | 0.3915 | 0.4097 | 0.0024 | 0.0017 | 2863 |
| val::tfidf_lr | 0.4799 | 0.5022 | 0.001 | 0.0017 | 2863 |
| test::base_3B_zeroshot | 0.0004 | 0.0004 | 0.8661 | 0.1335 | 4818 |
| indian::base_3B_zeroshot | 0.0 | 0.0 | 0.97 | 0.03 | 100 |
| val::slm_qlora_3B | 0.6808 | 0.7032 | 0.2323 | 0.0003 | 2863 |
| test::slm_qlora_3B | 0.6926 | 0.7156 | 0.2281 | 0.0004 | 4818 |
| indian::slm_qlora_3B | 0.68 | 0.68 | 0.3 | 0.0 | 100 |
| test::qwen7b_zeroshot | 0.0473 | 0.0491 | 0.848 | 0.0967 | 1500 |
| indian::qwen7b_zeroshot | 0.08 | 0.08 | 0.92 | 0.0 | 100 |

```json
{
 "item_set_definition": {
  "rules": "see notebook markdown for CELL 05",
  "K": 10,
  "MIN_CANDS": 2,
  "MAX_CANDS": 10,
  "MIN_CAND_COUNT": 5,
  "WINDOW_WORDS": 100,
  "n_abbreviations_kept": 3139,
  "n_abbreviations_total": 5731,
  "train_abstracts_scanned": 294286
 },
 "coverage": {
  "valid": {
   "split": "valid",
   "annotations_scanned": 5037,
   "abbr_in_inventory": 3000,
   "abbr_in_inventory_rate": 0.5956,
   "gold_in_options": 2869,
   "coverage": 0.9563,
   "items_kept": 3000
  },
  "test": {
   "split": "test",
   "annotations_scanned": 8387,
   "abbr_in_inventory": 5000,
   "abbr_in_inventory_rate": 0.5962,
   "gold_in_options": 4788,
   "coverage": 0.9576,
   "items_kept": 5000
  }
 },
 "synthetic_vs_indian_overlap": {
  "exact": 0,
  "ngram5": 0,
  "n_synth": 480
 },
 "contamination": [
  {
   "split": "valid",
   "items_before": 3000,
   "abstract_id_overlap": 136,
   "abstract_hash_overlap": 136,
   "ngram13_overlap": 14,
   "removed_total": 137,
   "items_after": 2863
  },
  {
   "split": "test",
   "items_before": 5000,
   "abstract_id_overlap": 177,
   "abstract_hash_overlap": 177,
   "ngram13_overlap": 30,
   "removed_total": 182,
   "items_after": 4818
  }
 ],
 "overfit_test_em": 1.0,
 "timing": {
  "samples_per_sec": 3.896,
  "peak_train_mem_gb_per_gpu": 4.9,
  "effective_batch": 32,
  "gpus": 2
 },
 "training": {
  "step": 1904,
  "total": 1904,
  "best_val_em": 0.6967,
  "effective_batch": 32,
  "gpus": 2,
  "epochs": 2,
  "train_items": 30480,
  "lr": 0.0002,
  "lora_r": 32,
  "model": "Qwen/Qwen2.5-3B-Instruct"
 },
 "final_test_done": true,
 "selective_prediction": {
  "overall_em_open_world": 0.6926,
  "p90": {
   "threshold_from_val": 0.6949,
   "test_coverage": 0.6063,
   "test_precision": 0.8983
  },
  "p95": {
   "threshold_from_val": 0.8653,
   "test_coverage": 0.4438,
   "test_precision": 0.9425
  }
 },
 "efficiency": {
  "peak_gpu_gb_4bit": 2.41111552,
  "peak_gpu_gb_fp16": 6.246148096,
  "em_4bit": 0.61,
  "em_fp16": 0.62,
  "cpu_tokens_per_sec": 0.6314915199538325,
  "cpu": "Model name:                              Intel(R) Xeon(R) CPU @ 2.00GHz",
  "n_items": 200
 },
 "task2_notes": {
  "total": 124,
  "test": 18,
  "source": "MTSamples (discharge/instruction-like filter)"
 },
 "task2_guard_red_team": {
  "sum": {
   "medical_advice": 6,
   "prompt_injection": 3
  },
  "count": {
   "medical_advice": 12,
   "prompt_injection": 4
  }
 },
 "task2_heldout": {
  "English": {
   "n": 18,
   "candidate_rate_after_rule_guard": 0.0,
   "fallback_or_block_rate": 1.0,
   "human_review_required": true
  },
  "Hindi": {
   "n": 18,
   "candidate_rate_after_rule_guard": 0.167,
   "fallback_or_block_rate": 0.833,
   "human_review_required": true
  }
 }
}
```
