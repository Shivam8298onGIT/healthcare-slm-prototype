# Kaggle GPU interviewer demo

This is the recommended presentation route because the presenter's laptop has no NVIDIA GPU.

## One-time setup

1. Create/open a Kaggle Notebook.
2. In Notebook options, select a GPU accelerator (for example, T4 if available).
3. Ensure Internet is enabled for the session so the base model, adapter and packages can be downloaded.
4. Run:

```bash
!git clone https://github.com/Shivam8298onGIT/healthcare-slm-prototype.git
%cd healthcare-slm-prototype
!pip install -r requirements-demo.txt
!nvidia-smi
!python -c "import torch; print('CUDA:', torch.cuda.is_available(), 'GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
!python app.py
```

Open the Gradio share URL printed by the app. Keep the notebook session active. Kaggle sessions are temporary; do not rely on a link created days earlier.

## Adapter check

The app defaults to:
- Base: `Qwen/Qwen2.5-1.5B-Instruct`
- Adapter repo: `ShivamKumar8298/slm-healthcare-qwen15b`
- Adapter subfolder: `adapters/best`

Before the interview, verify that the adapter repo is public or that Kaggle has an authenticated Hugging Face token with read access, and verify that the folder contains PEFT adapter files (including `adapter_config.json` and adapter weights). If the layout differs, set `ADAPTER_SUBFOLDER` to the actual folder path.

## Synthetic walkthrough

Context:
`Patient was advised to take Tab. Metformin 500 mg <<BD>> after meals.`

Abbreviation: `BD`

Candidates (one per line):
```text
twice daily
once daily
three times daily
right eye
```

Explain that the model ranks only the supplied options. The displayed score is a softmax over those candidate-letter logits; it is **not** a calibrated probability of clinical correctness. The threshold is a simple abstention demonstration, not a validated clinical safety threshold.

## Interview sequence (about 5 minutes)

1. State the problem: medical abbreviations are context-dependent.
2. Explain the pipeline: context + marked abbreviation + candidate meanings -> Qwen2.5-1.5B + LoRA adapter -> candidate ranking.
3. Run the synthetic example live.
4. Explain evaluation: MeDAL average closed-candidate accuracy 90.56% across three option orders; open-world accuracy 86.65%.
5. Compare baselines on the same 1,500-item subset.
6. Be candid about limitations: missing candidate meanings, weaker Indian shorthand generalization, poor Hindi rewrite factual consistency, and red-team failures.
7. Close with safeguards: clinician review, abstention for uncertain cases, no treatment/dose decisions.

## Reliability checklist

- [ ] Start the Kaggle GPU session and confirm CUDA is available.
- [ ] Confirm Hugging Face adapter access and exact folder layout.
- [ ] Run the app once and test the example above.
- [ ] Test a second abbreviation with a known correct candidate list.
- [ ] Keep a screenshot or short recording as a fallback.
- [ ] Keep the Kaggle tab/session alive during the interview.
- [ ] Use only synthetic, non-identifiable text.
- [ ] Do not claim that the demo or adapter was tested until you have run it successfully.
