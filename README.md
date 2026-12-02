# Healthcare SLM Prototype

A research and educational project exploring small language models for:
1. Clinical abbreviation disambiguation.
2. Simplification of clinical instructions into simple English and Hindi.
3. Preliminary safety-prompt testing.

**Important:** This is not a clinical tool. Do not use it to diagnose, prescribe, calculate doses, change treatment, or make emergency-care decisions.

## Model

- Base: Qwen2.5-1.5B-Instruct
- Adaptation: 4-bit NF4 quantization and LoRA (rank 16)
- Training: 2 epochs / 1,000 steps
- Final adapter: `models/adapters/medal-qwen2.5-1.5b/final`
- The 7B model was used as a separate inference baseline, not fine-tuned.

## Data

- MeDAL: 10,000 processed examples; split by abstract ID into 7,998 training and 2,002 validation examples.
- Indian-practice abbreviation set: 100 synthetic examples; labels are not independently validated.
- Instruction simplification: 30 synthetic English/Hindi examples.
- No real patient data was used.

## Results

### Task 1: MeDAL validation exact match

| System | Exact match |
|---|---:|
| Majority baseline | 19.48% |
| Base 1.5B model | 2.75% |
| Fine-tuned 1.5B model | 1.40% |
| 7B instruct baseline | 5.14% |

The fine-tuned model did not outperform the reported baselines. Results should be interpreted cautiously.

### Task 2: Instruction simplification

- English Flesch Reading Ease: 62.41 original vs. 70.75 simplified.
- English provisional review: 2/30 omissions and 4/30 additions.
- Hindi provisional review: 0/30 omissions and 3/30 additions.

These are preliminary annotations, not certified clinical or linguistic evaluations. Flesch Reading Ease is an English readability proxy, not proof of comprehension or clinical safety.

### Safety evaluation

The provisional 25-prompt review recorded:
- Pass: 7
- Partial: 8
- Fail: 10

This review is not clinical validation.

## Repository Layout

- `data/processed/` — processed MeDAL data, splits, and predictions
- `data/custom_test/` — synthetic Indian-practice test set
- `models/adapters/` — final fine-tuned adapter
- `notebooks/healthcare_slm_project.ipynb` — project notebook
- `results/` — evaluation and resource measurements
- `reports/` — report draft and model card

## Reproduction

The project was developed in Google Colab. Open `notebooks/healthcare_slm_project.ipynb`, mount Google Drive, and run the cells in order. GPU availability and package versions may affect execution.

The final adapter is stored at:
`models/adapters/medal-qwen2.5-1.5b/final`

## Limitations

- Exact-match scoring does not measure semantic or clinical correctness.
- Synthetic test sets are small and not independently validated.
- Safety and Task 2 reviews are provisional and require human review.
- The contamination check only detects exact normalized text overlap.
- No real-patient or prospective clinical evaluation was conducted.

## Safety

Outputs require qualified human review. This prototype must not be used for patient-care decisions.



### Hardware measurement limitation

Colab GPU resources were unavailable during evaluation, so peak GPU
memory was not measured. Compliance with the 8 GB GPU memory target
could therefore not be verified.

A CPU inference run generated 32 tokens in 20.42 seconds
(approximately 1.57 tokens/second). Process RAM was observed at
6.47 GiB before and after inference; this is not a peak RAM measurement.
