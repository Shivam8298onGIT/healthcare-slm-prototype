# Healthcare SLM Prototype
### Clinical Abbreviation Expansion and Plain-Language Rewriting

An experimental healthcare-focused Small Language Model (SLM) built using **Qwen2.5-3B-Instruct** and parameter-efficient QLoRA fine-tuning.

The project explores contextual medical abbreviation expansion and guarded plain-language rewriting of clinical notes.

**Author:** Shivam Kumar  
**Base model:** Qwen/Qwen2.5-3B-Instruct  
**Fine-tuning:** 4-bit QLoRA + LoRA  
**Training hardware:** 2 × NVIDIA Tesla T4  
**Training examples:** 30,480  
**Repository:** https://github.com/Shivam8298onGIT/healthcare-slm-prototype  
**Published adapter:** https://huggingface.co/ShivamKumar8298/healthcare-qwen25-3b

---

## 1. Project Overview

Healthcare professionals frequently use abbreviations in biomedical literature, prescriptions and clinical notes. Many abbreviations have multiple meanings, making contextual interpretation important.

This project investigates two tasks:

### Task 1: Clinical Abbreviation Expansion

The fine-tuned SLM receives a medical abbreviation with its surrounding context and generates its full expansion.

Example:

**Input:**
```text
Tab. Metformin 500 mg <<BD>> after meals
```

**Expected type of output:**
```text
EXPANSION: twice daily
```

The model generates the answer rather than selecting from multiple-choice options.

### Task 2: Plain-Language Clinical Rewriting

The system attempts to rewrite clinician-provided discharge or instruction-like notes into simpler language.

It uses the pretrained Qwen2.5-3B-Instruct model with rule-based input/output screening. It does not use a separately fine-tuned Task 2 adapter.

The screening rules aim to preserve clinical numbers, doses, units, routes and frequencies and reduce unsafe transformations. Human review remains mandatory.

---

## 2. Model Information

| Property | Details |
|---|---|
| Model | Qwen2.5-3B-Instruct |
| Parameters | Approximately 3 billion |
| Fine-tuning | QLoRA + LoRA |
| Quantization | 4-bit NF4 |
| LoRA rank | 32 |
| Learning rate | 0.0002 |
| Epochs | 2 |
| Training examples | 30,480 |
| Effective batch size | 32 |
| Precision | FP16 |
| Hardware | 2 × NVIDIA Tesla T4 |
| Gradient checkpointing | Enabled |
| Training steps | 1,904 |

The published Hugging Face artifact is a **LoRA adapter**, not the complete base model. The original Qwen2.5-3B-Instruct model must also be available.

---

## 3. Results

### MeDAL test set

The final cleaned MeDAL test set contains 4,818 examples.

| Model / Method | Open-world exact match |
|---|---:|
| Most-frequent-label baseline | 38.69% |
| TF-IDF + Logistic Regression | 46.64% |
| Qwen2.5-3B zero-shot | 0.04% |
| **Fine-tuned Qwen2.5-3B SLM** | **69.26%** |

Additional fine-tuned model results:

- In-candidate exact match: 71.56%
- Hallucination rate: 22.81%
- Omission rate: 0.04%
- Candidate-ranking accuracy: 89.54% on the reported ranking subset.

### Indian clinical test set

| Metric | Result |
|---|---:|
| Test examples | 100 |
| Exact match | 68% |
| Hallucination rate | 30% |
| Omission rate | 0% |
| Candidate-ranking accuracy | 93% |

**Test-set limitation:** 51 of the 100 Indian test items are AI-assisted drafts and require manual verification. These results are preliminary.

### Efficiency

| Measurement | Result |
|---|---:|
| 4-bit inference GPU memory | 2.41 GB |
| FP16 inference GPU memory | 6.25 GB |
| CPU generation speed | 0.63 tokens/second |
| Training throughput | 3.896 samples/second |

These are measured results from the project's recorded experiments, not guaranteed performance on other hardware.

---

## 4. Repository Structure

```text
healthcare-slm-prototype/
│
├── eval/
│   ├── indian_test_set.csv
│   ├── predictions/
│   └── audit/
│
├── model/
│   ├── adapter_config.json
│   └── adapter_model.safetensors
│
├── reports/
│   ├── results.json
│   ├── REPORT_NUMBERS.md
│   ├── contamination/
│   └── other evaluation outputs
│
├── src/
│   ├── common.py
│   ├── lmutil.py
│   ├── train_ddp.py
│   ├── gen_eval.py
│   └── chat_gen.py
│
├── AI_DISCLOSURE.md
├── DATA_SOURCES.md
├── MODEL_CARD.md
├── README.md
├── demo.py
└── requirements.txt
```

Some training inputs, configuration files and the final training notebook are not included in the current repository package. The structure above describes the principal committed components; evaluation and report subdirectories contain additional files.

---

## 5. Installation

### Requirements

- Python 3.10 or later
- PyTorch
- Transformers
- PEFT
- Accelerate
- BitsAndBytes
- Scikit-learn
- NVIDIA GPU recommended for 4-bit GPU inference

Install the dependencies:

```bash
pip install -r requirements.txt
```

The pinned PyTorch build in `requirements.txt` targets CUDA 13.0. If it is incompatible with your operating system or GPU environment, install a compatible PyTorch build using the official PyTorch installation instructions.

Check GPU availability:

```python
import torch

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

---

## 6. Download the Model

The base model:

https://huggingface.co/Qwen/Qwen2.5-3B-Instruct

The fine-tuned adapter:

https://huggingface.co/ShivamKumar8298/healthcare-qwen25-3b

The adapter is also mirrored in the repository under `model/`.

The base model and adapter must be used together for fine-tuned Task 1 inference.

---

## 7. Run the Demo

The demo script supports abbreviation expansion and plain-language rewriting.

### Task 1: Abbreviation expansion

```bash
python demo.py --adapter model --text "Tab. Metformin 500 mg <<BD>> after meals"
```

### Task 1: Candidate scoring

```bash
python demo.py --adapter model --text "Oxygen saturation 98% on <<RA>>" --options "room air|right atrium|rheumatoid arthritis"
```

### Task 1: Confidence-based abstention

```bash
python demo.py --adapter model --text "Tab. Metformin 500 mg <<BD>> after meals" --abstain 0.5
```

The abstention threshold is an experimental confidence filter, not a clinically calibrated probability.

### Task 2: Plain-language rewriting

```bash
python demo.py --rewrite "Take 1 tablet of Lasix 20 mg daily. Return if fever above 101." --lang English
```

### Run on CPU

```bash
python demo.py --cpu --adapter model --text "Tab. Metformin 500 mg <<BD>> after meals"
```

The first run requires access to the Hugging Face base model unless it is already cached locally. An offline run is possible only after the required model files have been downloaded.

---

## 8. Evaluation and Reproducibility

The project includes evaluation outputs, baseline comparisons, test predictions and contamination-audit material under `eval/` and `reports/`.

The recorded final MeDAL test set contains 4,818 examples after contamination filtering. The Indian clinical evaluation contains 100 examples.

The original experiment used a training and evaluation pipeline with a fixed seed of 42.

**Reproducibility limitation:** The current repository does not contain every artifact required for a clean, one-command reproduction of the original training and evaluation runs. In particular, the final training notebook, original data inputs and `configs/` directory are not included in the current package. The previously documented evaluation command depends on files that are not currently committed.

Consequently, the reported metrics should be understood as documented results from the original experiments, not as results independently reproduced by running this repository from a clean environment.

---

## 9. Dataset Sources

| Source | Project use |
|---|---|
| MeDAL | Main abbreviation-expansion training and evaluation data |
| MTSamples | Selected clinical notes for rewriting experiments |
| Indian clinical test set | Evaluation of Indian prescription and clinical shorthand |
| Qwen2.5-3B-Instruct | Pretrained base model |
| Qwen2.5-7B-Instruct | Additional zero-shot evaluation reference |

Download and licence information is documented in [DATA_SOURCES.md](DATA_SOURCES.md).

---

## 10. Limitations and Safety

This project is an experimental research prototype, not a medical device.

The model can generate plausible but incorrect medical expansions. Its performance on Indian clinical shorthand is not fully validated, and 51 Indian test examples require manual review.

The Task 2 screening rules cannot guarantee that a rewritten note preserves every clinical instruction.

**Do not use this model for:**

- Medical diagnosis or treatment decisions.
- Prescribing or changing medication doses.
- Replacing doctors, pharmacists or other qualified professionals.
- Unsupervised patient instructions.
- Emergency medical decisions.

All outputs require qualified human review before any clinical use.

---

## 11. Licensing

The base Qwen2.5-3B-Instruct model is listed under the Qwen Research License. The adapter does not override the base model's licence.

The MeDAL Hugging Face dataset card lists its licence as unknown. The MTSamples Kaggle page lists CC0. Users must check the original source terms and applicable rights before redistributing datasets or deploying the model.

See [DATA_SOURCES.md](DATA_SOURCES.md) and [MODEL_CARD.md](MODEL_CARD.md) for details.

---

## 12. AI Disclosure

ChatGPT (OpenAI) was used as an AI assistant for parts of the project's code review, debugging support and documentation work. The project author is responsible for checking, running, understanding and validating the final code and reported results.

The Indian clinical test set contains AI-assisted draft examples, as disclosed in the evaluation limitations.

---

## 13. References

1. Wen, Z., Lu, X. H., and Reddy, S. (2020). *MeDAL: Medical Abbreviation Disambiguation Dataset for Natural Language Understanding Pretraining*. Proceedings of the 3rd Clinical Natural Language Processing Workshop.
2. Qwen Team. *Qwen2.5 Technical Report*. https://arxiv.org/abs/2412.15115
3. Qwen2.5-3B-Instruct: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct
4. MeDAL dataset: https://huggingface.co/datasets/McGill-NLP/medal
5. MTSamples: https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions

---

## 14. Acknowledgement

This project was developed as an experimental application of small language models, parameter-efficient fine-tuning and healthcare natural language processing.

The work builds on publicly documented research, datasets and pretrained model contributions from their respective authors and publishers.
