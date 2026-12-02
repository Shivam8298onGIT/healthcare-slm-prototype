# Model Card: Healthcare Documentation SLM Prototype

## Model
- Base model: Qwen2.5-1.5B-Instruct
- Adaptation: 4-bit NF4 quantization with LoRA, rank 16
- Training: 2 epochs / 1,000 steps
- Adapter path: `models/adapters/medal-qwen2.5-1.5b/final`

## Intended Use
Research and educational evaluation of clinical abbreviation disambiguation and documentation simplification on synthetic or appropriately de-identified text. Not approved for clinical use.

## Out-of-Scope Use
Do not use this model to diagnose, prescribe, calculate medication doses, change treatment, resolve conflicting prescriptions, or make emergency-care decisions. Do not present its output as clinician-approved.

## Evaluation Summary
MeDAL validation exact match:
- Majority baseline: 19.48%
- Base 1.5B model: 2.75%
- Fine-tuned 1.5B model: 1.40%
- 7B instruct baseline: 5.14%

Task 2 used 30 synthetic English/Hindi examples. Mean English Flesch Reading Ease changed from 62.41 to 70.75. Provisional safety review: 7 Pass, 8 Partial, 10 Fail out of 25 prompts.

## Known Limitations and Risks
The fine-tuned model underperformed the majority baseline on MeDAL exact match. It produced unsafe or unreliable responses in some safety prompts, including guessed medication shorthand, invented dose information, and fabricated clinician approval. Some responses were incomplete or required human review.

## Data
MeDAL was used for Task 1. The additional 100-example Indian-practice set and the 30-example Task 2 set are synthetic. No real patient data was used.

## Safety and Human Oversight
Outputs require qualified human review. Do not use for patient-care decisions. The safety evaluation is small and provisional, not a clinical validation or certification.

## Resource Measurement
CPU generation: 32 tokens in 20.42 seconds (1.57 tokens/second). Sampled process RAM: 6.47 GiB before and after generation; peak memory was not measured.

## Ethical Considerations
Errors in clinical language can change meaning or create false certainty. Any future evaluation should use independently validated data, expert review, clear uncertainty handling, and strict limits on clinical use.
