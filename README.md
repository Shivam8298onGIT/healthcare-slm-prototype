# SLM for healthcare: abbreviation disambiguation + plain-language rewrite
Run on Kaggle (GPU T4, internet on). Open `notebook.ipynb`, add datasets `medal-emnlp` and `medicaltranscriptions`, add secret `HF_TOKEN`, run top to bottom.
Layout: `src/common.py` (shared prompt/cleaning), `configs/config.json`, `data/` (items, inventory), `eval/` (own test set, predictions, audit), `reports/` (all numbers, contamination table, curves), `demo.py`.
Reproduce the evaluation: load `ckpt_best` adapter + Qwen/Qwen2.5-1.5B-Instruct, score `data/test_items.jsonl.gz` with `letter_probs` (CELL 13). Seed 42. One GPU only (CUDA_VISIBLE_DEVICES=0), effective batch 32.
Offline demo: `python demo.py --adapter ckpt/best --text "Tab. Metformin 500 mg <<BD>> after meals" --options "twice daily|once daily|three times daily|right eye"`
See MODEL_CARD.md, DATA_SOURCES.md, AI_DISCLOSURE.md.
