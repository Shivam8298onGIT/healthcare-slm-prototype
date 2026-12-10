# MODEL CARD — Healthcare Abbreviation Disambiguation SLM
**Version:** 1.0 | **December 2026**  
**Base Model:** `Qwen/Qwen2.5-3B-Instruct`  
**Model:** https://huggingface.co/ShivamKumar8298/healthcare-qwen25-3b  
**Code:** https://github.com/Shivam8298onGIT/healthcare-slm-prototype

**1. Purpose:** A research prototype that identifies contextually appropriate expansions of medical abbreviations in clinical text. It also supports experimental clinical-text rewriting. It is not intended for autonomous clinical decisions.

**2. Training Data:** 30,480 examples, including 480 synthetic Indian clinical-shorthand examples. The primary source is MeDAL. Data preparation included cleaning, duplicate handling, and contamination checks. MeDAL licensing is unclear; MTSamples and synthetic data also require source and usage review.

**3. Training Method:** QLoRA fine-tuning of Qwen2.5-3B-Instruct using 4-bit quantization, LoRA rank 32, alpha 64, dropout 0.05, learning rate 0.0002, 2 epochs, and 1,904 steps on two NVIDIA Tesla T4 GPUs. The published artifact is a LoRA adapter and requires the base model.

**4. Evaluation Results:**

| Model | MeDAL Test EM | Indian Test EM |
|---|---:|---:|
| Most-frequent baseline | 38.69% | 23% |
| TF-IDF Logistic Regression | 46.64% | 24% |
| Qwen2.5-3B zero-shot | 0.04% | 0% |
| Fine-tuned SLM | **69.26%** | **68%** |

MeDAL test size: 4,818. Indian test size: 100. Candidate-ranking accuracy: 89.54% on a 1,500-item subset.

**5. Limitations and Failure Modes:** The model can confuse abbreviations with multiple meanings, hallucinate plausible expansions, or fail on rare and unfamiliar clinical shorthand. Measured hallucination rates were 22.81% on MeDAL and 30% on the Indian test. The small Indian test set does not establish broad clinical reliability. Rewriting outputs require human review.

**6. Safeguards:** Verify every prediction against its clinical context and authoritative references. Use abstention for uncertain predictions and require qualified healthcare-professional review.

**7. Prohibited Uses:** Do not use for autonomous diagnosis, prescribing, dosage calculation, treatment decisions, emergency triage, or unreviewed patient-record modification. It must not replace healthcare professionals or be presented as verified medical advice.

**8. Licensing and Disclosure:** The base model is subject to the Qwen Research License. MeDAL licensing is unclear; verify dataset and source terms before redistribution or commercial use. ChatGPT assisted with code review, debugging, and documentation. This model is an experimental research prototype, not a clinically validated system.
