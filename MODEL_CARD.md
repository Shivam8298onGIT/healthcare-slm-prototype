# Model Card: Healthcare SLM — Clinical Abbreviation Expansion and Plain-Language Rewriting

## 1. Model Overview

**Project name:** Healthcare Small Language Model (Healthcare SLM)  
**Published model:** [ShivamKumar8298/healthcare-qwen25-3b](https://huggingface.co/ShivamKumar8298/healthcare-qwen25-3b)  
**GitHub repository:** https://github.com/Shivam8298onGIT/healthcare-slm-prototype  
**Base model:** [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)  
**Architecture:** Qwen2.5 causal language model, approximately 3 billion parameters  
**Fine-tuning method:** QLoRA with LoRA adapters  
**Primary language:** English  
**Additional evaluation:** Indian clinical shorthand and English/Hindi rewriting examples  
**Recorded model and dataset download date:** 1 December 2026

This project investigates a compact language model for healthcare text-processing research. It focuses on contextual medical abbreviation expansion and guarded plain-language rewriting.

The published Hugging Face artifact is a LoRA adapter. It is not a complete standalone model and requires the specified Qwen2.5-3B-Instruct base model.

## 2. Intended Tasks

### Task 1 — Clinical Abbreviation Expansion

**Input:** A medical abbreviation marked within its surrounding biomedical or clinical text.

**Output:** The full expansion of the abbreviation, generated directly by the model.

The model is trained to write the expansion rather than select from multiple-choice options. Context is important because a single abbreviation can have different meanings in different medical settings.

Example input:

`Tab. Metformin 500 mg <<BD>> after meals`

The model attempts to generate the expansion of `BD` from the surrounding text.

The project also supports optional candidate scoring and confidence-based abstention in its inference utilities.

### Task 2 — Plain-Language Clinical Rewriting

The system attempts to rewrite clinician-provided discharge- or instruction-like text into simpler language.

This task uses the pretrained Qwen2.5-3B-Instruct base model with rule-based input/output screening. **It does not use a separately fine-tuned Task 2 adapter.**

The screening rules aim to preserve numbers, doses, units, routes and frequencies, reject medical-advice requests, and reduce prompt-injection risks.

Screening is not a guarantee of clinical correctness. Every candidate output requires qualified human review.

## 3. Training Data

### MeDAL

The primary abbreviation-expansion dataset is MeDAL. It contains biomedical abstracts and annotated abbreviation meanings.

Project preprocessing used:

- Maximum candidate meanings: 10.
- Minimum candidate meanings: 2.
- Minimum candidate frequency: 5.
- Context window: 100 words.
- Abbreviations retained: 3,139 out of 5,731.

### Final training collection

| Item | Value |
|---|---:|
| Total training examples | 30,480 |
| Synthetic Indian-shorthand examples | 480 |
| Training epochs | 2 |
| Effective batch size | 32 |

The 480 synthetic examples were included to improve exposure to Indian clinical shorthand. The separate Indian test set contains 100 items, of which 51 are AI-assisted drafts requiring manual verification.

### Task 2 data

MTSamples was used to prepare selected discharge- and instruction-like examples. The reported Task 2 collection contains 124 selected notes, with 18 English and 18 Hindi held-out evaluation examples.

## 4. Training Configuration

| Configuration | Value |
|---|---|
| Base model | Qwen2.5-3B-Instruct |
| Fine-tuning | QLoRA + LoRA |
| Quantization | 4-bit NF4 |
| Double quantization | Enabled |
| LoRA rank | 32 |
| Learning rate | 0.0002 |
| Epochs | 2 |
| Effective batch size | 32 |
| Training examples | 30,480 |
| Hardware | 2 × NVIDIA Tesla T4 |
| Precision | FP16 |
| Gradient checkpointing | Enabled |
| Completed training steps | 1,904 |
| Measured training throughput | 3.896 samples/second |
| Peak training GPU memory | Approximately 4.9 GB per GPU |
| Best recorded validation exact match | 69.67% |

The best adapter was selected using validation performance. The complete training notebook and original training inputs are not included in the current repository package, so the training run is documented but not fully reproducible from the committed files alone.

## 5. Evaluation Methodology

The abbreviation-expansion model was evaluated using the following metrics:

- **Open-world exact match:** Whether the generated expansion exactly matches the reference answer.
- **In-candidate exact match:** Exact match for examples where the correct expansion is represented in the candidate set.
- **Hallucination rate:** Incorrect generated expansions.
- **Omission rate:** Cases where the model fails to provide an expected answer.
- **Candidate-ranking accuracy:** Whether the correct expansion is ranked appropriately among the available candidates.

The final cleaned MeDAL test set contains 4,818 examples. The separate Indian clinical test set contains 100 items.

Potential overlap was checked using abstract identifiers, hashes and n-gram matching. The audit removed 137 validation examples and 182 test examples. These checks reduce duplication risk but do not prove the absence of every possible semantic overlap.

## 6. MeDAL Test Results

| Model / Method | Open-world EM | In-candidate EM | Hallucination | Omission |
|---|---:|---:|---:|---:|
| Most-frequent training label | 38.69% | 40.43% | 0.08% | 0.19% |
| TF-IDF + Logistic Regression | 46.64% | 48.74% | 0.06% | 0.19% |
| Qwen2.5-3B zero-shot | 0.04% | 0.04% | 86.61% | 13.35% |
| **Fine-tuned Qwen2.5-3B SLM** | **69.26%** | **71.56%** | **22.81%** | **0.04%** |

**Fine-tuned model candidate-ranking accuracy:** 89.54% on the reported closed-candidate ranking evaluation subset of 1,500 examples.

The fine-tuned model improved open-world exact match by 30.57 percentage points over the most-frequent-label baseline and 22.62 percentage points over TF-IDF.

The 22.81% hallucination rate remains a major limitation.

### Additional Qwen2.5-7B zero-shot reference

The Qwen2.5-7B zero-shot model achieved 4.73% open-world exact match on a 1,500-item MeDAL subset. It was an additional reference only, not the model used for adapter training. Its smaller evaluation subset should be considered when interpreting the result.

## 7. Independent Indian Clinical Test Results

| Metric | Result |
|---|---:|
| Test items | 100 |
| Open-world exact match | 68% |
| In-candidate exact match | 68% |
| Hallucination rate | 30% |
| Omission rate | 0% |
| Candidate-ranking accuracy | 93% |

The most-frequent-label baseline achieved 23% exact match, while TF-IDF achieved 24%.

**Important evaluation limitation:** 51 of the 100 test items are AI-assisted drafts that require manual verification. The results are preliminary and must not be presented as a fully clinician-validated benchmark.

## 8. Selective Prediction and Efficiency

A validation-selected confidence threshold was used to examine selective prediction:

| Validation percentile | Test coverage | Test precision |
|---|---:|---:|
| P90 | 60.63% | 89.83% |
| P95 | 44.38% | 94.25% |

Higher thresholds reduce the number of answers accepted, while increasing precision in the reported experiment. These results do not establish calibrated clinical confidence.

Reported efficiency measurements:

| Measurement | Result |
|---|---:|
| 4-bit inference peak GPU memory | 2.41 GB |
| FP16 inference peak GPU memory | 6.25 GB |
| CPU throughput | 0.63 generated tokens/second |
| CPU used | Intel Xeon @ 2.00 GHz |
| 4-bit exact match in efficiency experiment | 61% |
| Merged FP16 exact match in efficiency experiment | 62% |

The efficiency comparison used a separate 200-item experiment and should not be confused with the full MeDAL test results.

## 9. Task 2 Guard Evaluation

The held-out rewriting evaluation contained 18 English and 18 Hindi examples.

| Language | Examples | Candidate rate after guard | Fallback or block rate |
|---|---:|---:|---:|
| English | 18 | 0% | 100% |
| Hindi | 18 | 16.7% | 83.3% |

The conservative guard frequently blocked or routed examples to fallback. This reduces the number of candidate rewrites and shows that the current rewriting pipeline needs further development.

The red-team evaluation also tested medical-advice requests and prompt-injection attempts. Rule-based checks are not a substitute for clinical validation or a formal safety guarantee.

## 10. Known Limitations and Failure Modes

1. **Hallucinations:** The model can generate plausible but incorrect medical expansions.
2. **Contextual ambiguity:** An abbreviation can have multiple meanings, and the model may choose the wrong one.
3. **Domain shift:** MeDAL is primarily biomedical literature, whereas Indian clinical shorthand often appears in prescriptions and clinical notes.
4. **Limited Indian test validation:** 51 test items are AI-assisted drafts and need manual verification.
5. **Task 2 semantic risk:** Rule checks cannot guarantee that every clinical instruction is preserved.
6. **Limited language coverage:** The project is primarily English-focused; the Hindi rewriting evaluation is small.
7. **Reproducibility:** The complete training notebook, configuration files and original data inputs are not all included in the current repository.

## 11. Intended Use

This model is intended for:

- Academic research into compact healthcare language models.
- Experimental medical abbreviation-expansion evaluation.
- Research into contextual disambiguation.
- Prototype testing of guarded plain-language rewriting.
- Educational demonstrations of parameter-efficient fine-tuning.

## 12. Out-of-Scope Uses and Safety

**This model is not a medical device and is not approved for clinical decision-making.**

Do not use it to:

- Diagnose diseases or interpret symptoms for treatment decisions.
- Recommend, prescribe or modify medication doses.
- Replace a doctor, pharmacist or other qualified healthcare professional.
- Generate unsupervised patient instructions.
- Make emergency-care decisions.
- Process confidential patient information without appropriate authorisation and safeguards.

Every output must be checked by a qualified healthcare professional before any clinical use. If the model is uncertain or produces an unsupported expansion, the result should be referred to a human reviewer.

## 13. Licence and Ownership

The adapter is published at [ShivamKumar8298/healthcare-qwen25-3b](https://huggingface.co/ShivamKumar8298/healthcare-qwen25-3b). The base model is Qwen2.5-3B-Instruct and is listed under the Qwen Research License.

The adapter's availability does not override the base model's licence or the rights associated with the underlying datasets. Users must review all applicable licence terms before redistribution or deployment. MeDAL's Hugging Face dataset card lists its licence as unknown; MTSamples' Kaggle page lists CC0.

## 14. Citation

**MeDAL:**

Wen, Z., Lu, X. H., and Reddy, S. (2020). *MeDAL: Medical Abbreviation Disambiguation Dataset for Natural Language Understanding Pretraining*. Proceedings of the 3rd Clinical Natural Language Processing Workshop.

**Qwen2.5:**

Qwen Team. *Qwen2.5 Technical Report*. https://arxiv.org/abs/2412.15115

**Project model:**

ShivamKumar8298. *Healthcare Qwen2.5-3B LoRA Adapter*. https://huggingface.co/ShivamKumar8298/healthcare-qwen25-3b
