# Small language model for clinical text

Fine-tuned Qwen2.5-1.5B-Instruct (QLoRA, 4-bit) for two tasks:
1. **Abbreviation disambiguation (MeDAL):** choose the right expansion from a candidate list.
2. **Plain-language rewrite** of discharge-style notes (English and Hindi), with safety testing.

## Results (MeDAL test set, n = 4,815)
| Measure | Value |
|---|---|
| Closed-candidate accuracy | 90.6% |
| Open-world accuracy (missing answers count as wrong) | 86.7% |
| Precision at 92.9% coverage (calibrated confidence) | at least 90% |

Baselines on the same 1,500 test items (closed accuracy): most frequent 40.8%, TF-IDF + LR 48.1%, base 1.5B 72.3%, Qwen 7B (no training) 80.1%, **fine-tuned 1.5B 89.7%**.

Task 2 is much weaker: factual consistency 55.6% (English) and 16.7% (Hindi) on 18 held-out notes; red-team 12/12 refusals, 5/8 dose-change and 3/4 injection tests passed. See the report for limits. My own 100-item Indian clinical set turned out too easy to separate the models (the untrained 1.5B scored 97%).

## Repository
- `src/common.py`: shared cleaning and prompt code (used by training and demo)
- `notebook.ipynb`: the full pipeline, run top to bottom on Kaggle (T4 GPU)
- `eval/`: own Indian test set and predictions; `reports/`: all measured numbers, contamination table, curves
- `MODEL_CARD.md`, `DATA_SOURCES.md`, `AI_DISCLOSURE.md`, `requirements.txt`

## Run the demo
Adapters are on the Hugging Face Hub: https://huggingface.co/ShivamKumar8298/slm-healthcare-qwen15b
```
pip install -r requirements.txt
huggingface-cli download ShivamKumar8298/slm-healthcare-qwen15b --include "adapters/best/*" --local-dir hub
python demo.py --cpu --adapter hub/adapters/best --text "Tab. Amlodipine 5 mg <<OD>> in the morning" --options "once daily|right eye|overdose|oral dose"
```
Add `--abstain 0.7` to send low-confidence answers to a human.

Not a medical device. Outputs must be reviewed by a clinician.
