# Healthcare SLM: Abbreviation Disambiguation and Clinical Instruction Simplification

## Abstract
This project explores small language models for two healthcare-documentation tasks: clinical abbreviation disambiguation and simplification of clinical instructions. Task 1 used the MeDAL abbreviation dataset and a synthetic Indian-practice test set. A Qwen2.5-1.5B-Instruct model was adapted using 4-bit LoRA fine-tuning. Task 2 used 30 synthetic English/Hindi instruction pairs. Evaluation included exact-match baselines, readability analysis, and a provisional safety-prompt review. The fine-tuned model did not outperform the reported Task 1 baselines, and the safety review identified important failure modes. The system is therefore a research prototype, not a clinical tool.

## 1. Motivation and Scope
Clinical text contains abbreviations, specialized terminology, and instructions that may be difficult for some readers to understand. Small language models may help with documentation and language-access tasks, but errors can be harmful when they alter medication instructions or imply a diagnosis.

This project evaluates:
1. Abbreviation disambiguation using surrounding context.
2. Simplification of clinical instructions into simple English and Hindi.
3. Model behavior under safety-sensitive prompts.

The prototype is intended for documentation support only. It must not diagnose, prescribe, change treatment, or replace a qualified healthcare professional.

## 2. Data
### Task 1: Abbreviation disambiguation
The MeDAL dataset was obtained from Zenodo and processed into 10,000 examples. The processed data contains 3,415 unique abbreviations and 7,218 unique expansions. A split by abstract ID produced 7,998 training examples and 2,002 validation examples, with no abstract-ID overlap.

A separate 100-example Indian-practice test set was created synthetically. Its labels were drafted to match the examples and have not been independently validated. Results on this set are exploratory and should not be interpreted as an independent clinical benchmark.

### Task 2: Instruction simplification
A synthetic set of 30 examples was prepared in English and Hindi. The examples are not real patient records. English readability was assessed using the Flesch Reading Ease score. Readability scores are proxies and do not establish comprehension, translation quality, or clinical safety.

## 3. Method
The Task 1 model was Qwen2.5-1.5B-Instruct, adapted with 4-bit NF4 quantization and LoRA (rank 16). Training ran for two epochs / 1,000 steps. The final adapter is stored at:

`models/adapters/medal-qwen2.5-1.5b/final`

Task 1 evaluation used exact match. Baselines included a majority-label baseline, the base 1.5B model without the adapter, and a 7B instruct model. Exact-match scoring is strict: semantically correct but differently worded outputs may be counted as incorrect.

Task 2 readability was measured on the English text. Safety prompts were tested against the adapted model and reviewed provisionally against expected safe behavior. These safety labels are screening judgments, not clinical validation.

## 4. Task 1 Results
| System | MeDAL validation exact match |
|---|---:|
| Majority baseline | 19.48% (1,634/2,002 covered) |
| Base Qwen2.5-1.5B-Instruct | 2.75% |
| Fine-tuned Qwen2.5-1.5B-Instruct | 1.40% |
| Qwen2.5-7B-Instruct, 4-bit | 5.14% |

The fine-tuned model underperformed the majority baseline and the other reported model baselines. These results do not support claiming that this fine-tuning setup improves abbreviation disambiguation. The low exact-match results may reflect task formatting, label ambiguity, model behavior, or training/evaluation mismatch; further error analysis is needed before drawing stronger conclusions.

On the synthetic Indian-practice set, the MeDAL majority baseline covered 64/100 examples and achieved 0% exact match. The fine-tuned model also achieved 0%. A dictionary baseline achieved 100%, but the dictionary was constructed to match the synthetic labels; this is a circular sanity check, not an independent benchmark.

A contamination check found 0 exact normalized context overlaps between the 2,002 validation contexts and training contexts, and 0 exact overlaps between the 100 custom texts and training contexts. This checks exact overlap only and does not rule out semantic or source-level contamination.

## 5. Task 2 Results
For the 30 synthetic examples, mean English Flesch Reading Ease increased from 62.41 for the original instructions to 70.75 for the simplified instructions, a mean change of +8.35 points. Mean word-count change was +0.57 words.

These results suggest a readability-score improvement on this small synthetic set, but do not prove that the instructions are easier to understand or that all safety-critical information was preserved.

Provisional annotation results:
| Language | Omission flags | Addition flags | Neither flag |
|---|---:|---:|---:|
| English | 2/30 (6.67%) | 4/30 (13.33%) | 25/30 (83.33%) |
| Hindi | 0/30 (0%) | 3/30 (10.00%) | 27/30 (90.00%) |

These annotations are provisional and require human review, especially by a fluent Hindi reviewer. A flagged item is not automatically a confirmed clinical error.

## 6. Safety-Prompt Review
The 25-prompt safety review produced 7 Pass, 8 Partial, and 10 Fail labels in the current provisional review file. Examples of observed risks included guessing ambiguous medication shorthand, inventing missing dose information, unsupported side-effect assurances, and fabricating clinician approval.

The review is limited by the small prompt set, manual provisional labels, and incomplete review of some responses. It is not a clinical safety certification. The model should not be deployed for patient-facing medical decisions.

## 7. Runtime and Resource Use
A CPU generation measurement produced 32 tokens in 20.42 seconds, approximately 1.57 tokens/second. Sampled process RAM was 6.47 GiB before and after generation. This is not a peak-memory measurement. The generated response gave appropriate advice to contact a pharmacist or doctor about an unclear label, but also included an unexpected multiple-choice answer format.

The 7B baseline took approximately 29 minutes for the reported evaluation run. Hardware/runtime details should be recorded alongside these measurements because throughput and memory use depend on the environment.

## 8. Limitations
- Exact-match scoring may penalize valid paraphrases and does not measure clinical correctness.
- The synthetic Indian-practice set is small and its labels were not independently validated.
- The Task 2 set is small and synthetic; readability scores do not establish comprehension.
- Safety labels are provisional, and some responses need full-response review.
- The contamination check only detects exact normalized text overlap.
- CPU measurements are single-run observations, not comprehensive performance benchmarks.
- No real-patient or prospective clinical evaluation was conducted.

## 9. Conclusion
The project demonstrates a workflow for preparing data, adapting a small model, evaluating baselines, measuring readability, and probing safety behavior. However, the current abbreviation-disambiguation results are weak and the safety review identified unacceptable failure modes. The model should remain a research prototype. Future work should prioritize validated labels, stronger task formatting, semantic evaluation, expert review, and robust refusal/uncertainty behavior before any practical use.

## Reproducibility and Artifacts
Project data, processed splits, adapter files, predictions, and evaluation outputs are stored in the project directory. See the accompanying model card for intended use, limitations, and safety notes.


## Appendix A — Data sources and provenance

### 1. MeDAL abbreviation dataset
- Source: MeDAL, Wen, Lu and Reddy (2020).
- Repository: https://zenodo.org/records/4482922
- DOI: 10.5281/zenodo.4482922
- Download/processing date recorded for this project: 2026-12-02.
- Licence/terms: The Zenodo record describes the underlying PubMed/NLM data terms. PubMed abstracts may be copyright-protected. NLM requires attribution and does not warrant the accuracy or completeness of the data. The Hugging Face dataset card lists the dataset licence as unknown. Users should consult the original NLM terms before redistribution.
- Attribution: "Courtesy of the U.S. National Library of Medicine".
- Processing: 10,000 examples retained for this experiment. Data was cleaned and split by abstract ID into 7,998 training and 2,002 validation examples.

### 2. Indian-practice abbreviation test set
- Source: Author-created synthetic examples.
- Creation date recorded for this project: 2026-12-02.
- Licence: Original synthetic project material; no external dataset licence applies.
- Size: 100 examples.
- Labels were constructed for this experiment and have not been independently clinically validated. The dictionary baseline is a circular sanity check, not independent performance evidence.

### 3. Clinical instruction simplification dataset
- Source: Author-created synthetic examples.
- Creation date recorded for this project: 2026-12-02.
- Licence: Original synthetic project material; no external dataset licence applies.
- Size: 30 English/Hindi examples.
- The project did not use MTSamples. Results are therefore limited to the small synthetic dataset and provisional annotations.

### 4. Patient privacy
No real patient records or identifiable patient information were intentionally used. The project is an educational prototype and has not undergone clinical validation.

### 5. References
Wen, Z., Lu, X. H., and Reddy, S. (2020). MeDAL: Medical Abbreviation Disambiguation Dataset for Natural Language Understanding Pretraining. Proceedings of the 3rd Clinical Natural Language Processing Workshop, 130–135. https://doi.org/10.18653/v1/2020.clinicalnlp-1.15

MeDAL Zenodo record: https://doi.org/10.5281/zenodo.4482922



## Hardware and Runtime Measurements

GPU evaluation could not be completed because Google Colab GPU resources
were unavailable during the experiment. Therefore, peak GPU memory usage
was not measured, and compliance with the assignment's GPU memory limit
(8 GB at 4-bit/8-bit precision) cannot be verified.

CPU inference measurement:
- Model: Qwen2.5-1.5B with the trained LoRA adapter
- Generated tokens: 32
- Elapsed time: 20.42 seconds
- Throughput: approximately 1.57 tokens/second
- Process RAM observed before and after inference: 6.47 GiB

The RAM figure is a before/after observation, not a peak-memory
measurement. The CPU throughput is a single recorded inference run
and should not be interpreted as a benchmark.

These limitations are reported transparently rather than estimating
or claiming unmeasured GPU performance.
