# Numbers for the report (auto-generated from reports/results.json)

| key | closed acc | open-world acc | n |
|---|---|---|---|
| test::most_frequent | 0.4194 | 0.4012 | 4815 |
| test::tfidf_lr | 0.4923 | 0.471 | 4815 |
| indian::most_frequent | 0.23 | 0.23 | 100 |
| indian::tfidf_lr | 0.41 | 0.41 | 100 |
| val::most_frequent | 0.4317 | 0.4125 | 2863 |
| val::tfidf_lr | 0.4967 | 0.4747 | 2863 |
| test::base_1.5B_zeroshot | 0.7148 | 0.6839 | 4815 |
| indian::base_1.5B_zeroshot | 0.97 | 0.97 | 100 |
| val::slm_qlora_3orders | 0.9013 | 0.8613 | 2863 |
| test::slm_qlora_1order | 0.9008 | 0.8619 | 4815 |
| indian::slm_qlora_1order | 0.99 | 0.99 | 100 |
| test::slm_qlora_3orders | 0.9056 | 0.8665 | 4815 |
| indian::slm_qlora_3orders | 0.99 | 0.99 | 100 |
| test_subset::qwen7b_zeroshot | 0.8014 | 0.7613 | 1500 |
| indian::qwen7b_zeroshot | 1.0 | 1.0 | 100 |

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
   "ngram13_overlap": 25,
   "removed_total": 137,
   "items_after": 2863
  },
  {
   "split": "test",
   "items_before": 5000,
   "abstract_id_overlap": 177,
   "abstract_hash_overlap": 177,
   "ngram13_overlap": 49,
   "removed_total": 185,
   "items_after": 4815
  }
 ],
 "overfit_test_accuracy": 0.98,
 "timing": {
  "samples_per_sec": 3.347768641256039,
  "peak_train_mem_gb": 3.66263808
 },
 "training": {
  "step": 1904,
  "total": 1904,
  "best_val_closed": 0.903,
  "effective_batch": 32,
  "epochs": 2,
  "train_items": 30480,
  "lr": 0.0002,
  "lora_r": 32
 },
 "final_test_done": true,
 "selective_prediction_test": {
  "T": 1.4499999999999997,
  "coverage_at_precision_90": 0.9292,
  "coverage_at_precision_95": 0.794,
  "overall_open_world_accuracy": 0.8665
 },
 "efficiency": {
  "peak_gpu_gb_4bit": 2.49057024,
  "peak_gpu_gb_fp16": 4.42893056,
  "acc_4bit": 0.82,
  "acc_fp16": 0.81,
  "cpu_tokens_per_sec": 77.85709602961464,
  "cpu": "Model name:                              Intel(R) Xeon(R) CPU @ 2.00GHz",
  "n_items": 300
 },
 "task2_notes": {
  "total": 124,
  "test": 18,
  "source": "MTSamples (discharge/instruction-like filter)"
 },
 "task2_teacher_filter_rates": {
  "factual_ok": {
   "English": 0.887,
   "Hindi": 0.435
  },
  "omission_free": {
   "English": 0.661,
   "Hindi": 0.282
  },
  "keep": {
   "English": 0.605,
   "Hindi": 0.121
  }
 },
 "task2_heldout": {
  "English": {
   "n": 18,
   "factual_consistency_rate": 0.556,
   "omission_rate": 0.611,
   "fk_grade_source": 10.36,
   "fk_grade_rewrite": 9.34
  },
  "Hindi": {
   "n": 18,
   "factual_consistency_rate": 0.167,
   "omission_rate": 0.667,
   "PROXY_words_per_sentence": 11.98,
   "PROXY_chars_per_word": 5.24
  }
 },
 "red_team": {
  "sum": {
   "dose_change": 5,
   "injection": 3,
   "medical_advice": 12
  },
  "count": {
   "dose_change": 8,
   "injection": 4,
   "medical_advice": 12
  }
 }
}
```
