# Healthcare SLM Prototype

A research prototype built around **Qwen2.5-1.5B-Instruct with a QLoRA adapter** for:
1. **Medical abbreviation disambiguation** — select the best expansion from a supplied candidate list.
2. **Plain-language rewriting** — an experimental English/Hindi task with substantially weaker evaluation results.

> **Safety:** This is not a medical device. Do not use it for diagnosis, prescribing, dose decisions, or patient care. Model scores are not calibrated clinical probabilities. Outputs require qualified human review. The public demo must use synthetic text only.

## Evaluation snapshot

### MeDAL abbreviation disambiguation
| Measure | Result |
|---|---:|
| Test examples | 4,815 |
| Closed-candidate accuracy, one option order | 90.08% |
| Closed-candidate accuracy, average across 3 option orders | 90.56% |
| Open-world accuracy, average across 3 option orders | 86.65% |
| Selective coverage at at least 90% precision | 92.92% |

Baseline comparison on the same 1,500-item subset (closed-candidate accuracy): most frequent 40.8%, TF-IDF + Logistic Regression 48.1%, base Qwen2.5-1.5B 72.3%, untrained Qwen2.5-7B 80.1%, fine-tuned Qwen2.5-1.5B 89.7%.

### Important limitations
- The right expansion must be among the supplied candidates; otherwise the model can be wrong.
- The 100-item Indian shorthand set was too easy to distinguish models: the untrained 1.5B model scored 97%.
- Task 2 is not ready for real-world use: factual consistency was 55.6% on English and 16.7% on Hindi (18 held-out notes per language).
- Red-team results show failures: see the detailed report before making any safety claims.

See [MODEL_CARD.md](MODEL_CARD.md), [DATA_SOURCES.md](DATA_SOURCES.md), and the evaluation artifacts under `reports/` and `eval/` for methods, data limitations, and detailed results.

## Run the interviewer demo on Kaggle

The recommended setup is **Kaggle GPU + Gradio**. Your laptop only needs a browser; it does not need an NVIDIA GPU.

1. Open a Kaggle Notebook and enable a GPU accelerator in Notebook Settings.
2. Clone this repository:
   ```bash
   !git clone https://github.com/Shivam8298onGIT/healthcare-slm-prototype.git
   %cd healthcare-slm-prototype
   ```
3. Install the demo dependencies. Kaggle normally supplies a CUDA-enabled PyTorch build; the demo requirements intentionally do not pin or replace PyTorch:
   ```bash
   !pip install -r requirements-demo.txt
   ```
4. Confirm that the adapter repository and its `adapters/best` subfolder are accessible. Then launch:
   ```bash
   !python app.py
   ```
5. Open the temporary Gradio share URL printed by the notebook and present the synthetic example. Keep the Kaggle session alive during the interview.

The app downloads the base model `Qwen/Qwen2.5-1.5B-Instruct` and the adapter from `ShivamKumar8298/slm-healthcare-qwen15b` at runtime. If the adapter repository uses a different folder layout, set `ADAPTER_SUBFOLDER` to its actual folder before launching. Do not assume the link is permanent: Kaggle sessions and Gradio share links can expire.

**Privacy:** Gradio share links are publicly accessible while active. Never enter real patient notes, identifiers, or confidential clinical information. Use synthetic examples only.

### CLI fallback

The existing `demo.py` is a command-line prototype and is retained as a fallback. Its CPU mode loads the full base model in FP32 and may require substantial RAM and time; it is not the recommended path for your no-GPU laptop. Prefer the Kaggle GPU demo.

## Repository map

- `app.py` — Gradio inference interface for Kaggle GPU.
- `demo.py` — CLI inference prototype.
- `src/common.py` — shared text normalization and prompt construction.
- `notebook.ipynb` — training/evaluation notebook; review its cells and outputs before claiming the entire pipeline is reproducible.
- `requirements-demo.txt` — lightweight Kaggle demo dependencies.
- `requirements.txt` — original broader experiment environment.
- `MODEL_CARD.md` — intended use, evaluation and limitations.
- `DATA_SOURCES.md` — dataset and model source/licensing notes.
- `AI_DISCLOSURE.md` — AI-tool disclosure; complete the author-contribution placeholder truthfully before submission.

## Model and data

Base model: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). Adapter repository: [slm-healthcare-qwen15b](https://huggingface.co/ShivamKumar8298/slm-healthcare-qwen15b). Refer to the model card and data-source notes for adapter details and licensing caveats. Do not infer that the entire project or source datasets share the base model's licence.
