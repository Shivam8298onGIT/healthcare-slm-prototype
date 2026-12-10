# Data Sources and Licensing

This document records the datasets, pretrained models, and project-created evaluation material used in the Healthcare Small Language Model project.

**Recorded download date:** 1 December 2026  
**Project:** Clinical abbreviation expansion and plain-language rewriting  
**Repository:** [healthcare-slm-prototype](https://github.com/Shivam8298onGIT/healthcare-slm-prototype)

> The download date above is the date recorded for this project. Dataset and model licences are described separately because a download date does not establish ownership or grant additional usage rights.

## 1. MeDAL — Medical Abbreviation Disambiguation Dataset

- **Dataset:** MeDAL (Medical Abbreviation Disambiguation Dataset)
- **Primary dataset page:** https://huggingface.co/datasets/McGill-NLP/medal
- **Project download source:** Kaggle dataset `xhlulu/medal-emnlp`
- **Original project:** https://github.com/McGill-NLP/medal
- **Research paper:** Wen, Z., Lu, X. H., and Reddy, S. (2020), *MeDAL: Medical Abbreviation Disambiguation Dataset for Natural Language Understanding Pretraining*.
- **Publication:** Proceedings of the 3rd Clinical Natural Language Processing Workshop.
- **Recorded download date:** 1 December 2026
- **Dataset-card licence status:** Unknown on the Hugging Face dataset page.

### Description and use

MeDAL contains biomedical abstracts with abbreviation annotations. It is designed for medical abbreviation disambiguation. The project uses the surrounding biomedical text and annotated expansion to create contextual abbreviation-expansion examples.

The original dataset includes the fields `abstract_id`, `text`, `location`, and `label`. The project processes these annotations to construct examples for supervised fine-tuning and evaluation.

### Project preprocessing

The project applied the following selection rules:

- Candidate inventory size: maximum 10 meanings.
- Minimum candidate meanings: 2.
- Minimum candidate frequency: 5.
- Context window: 100 words.
- Abbreviations retained after filtering: 3,139 out of 5,731.
- Training abstracts scanned during inventory construction: 294,286.

The final training collection contained 30,480 examples, including 480 synthetic Indian-shorthand examples.

### Licensing and attribution

The Hugging Face dataset card currently identifies the licence as unknown. Its documentation states that the original data was retrieved and modified from the U.S. National Library of Medicine (NLM).

The NLM terms state that users must acknowledge NLM as the source, must not imply NLM endorsement, and must recognise that some PubMed/MEDLINE abstracts may be protected by copyright. The NLM does not provide a blanket copyright clearance for every abstract.

This project therefore does not claim that the entire MeDAL dataset is public domain or that every abstract is freely redistributable. Users should review the original dataset documentation and applicable NLM and source-publication terms before redistributing or using the data commercially.

**Attribution:** "Courtesy of the U.S. National Library of Medicine" where applicable to the underlying NLM data.

## 2. MTSamples — Medical Transcriptions

- **Dataset:** Medical Transcriptions
- **Kaggle source:** https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions
- **Original website:** https://www.mtsamples.com/
- **Recorded download date:** 1 December 2026
- **Kaggle dataset licence:** CC0 1.0 Universal (Public Domain Dedication), as listed on the Kaggle dataset page.

### Description and use

MTSamples contains sample medical transcriptions across multiple medical specialties. The project uses selected discharge- and instruction-like notes to explore plain-language clinical rewriting.

The project records 124 selected notes, including 18 held-out English examples and 18 held-out Hindi evaluation examples in the reported Task 2 evaluation.

### Licensing and limitations

The Kaggle dataset page lists CC0. This is the licence declared by the dataset publisher on Kaggle; it should not be interpreted as independent verification of the copyright status of every transcription originally scraped from MTSamples.

The source website and original content may have separate terms or rights. Users should check the source terms before redistributing the raw transcriptions.

The project does not publish patient records or claim that the sample transcriptions represent a complete or representative clinical population.

## 3. Qwen2.5-3B-Instruct — Base Language Model

- **Model:** Qwen2.5-3B-Instruct
- **Hugging Face:** https://huggingface.co/Qwen/Qwen2.5-3B-Instruct
- **Publisher:** Qwen
- **Recorded download date:** 1 December 2026
- **Licence shown on model page:** Qwen Research License.

### Project use

Qwen2.5-3B-Instruct is the pretrained base model used for the abbreviation-expansion adapter and the guarded plain-language rewriting experiment.

For Task 1, the project applies 4-bit QLoRA fine-tuning with LoRA adapters. For Task 2, the pretrained base model is used with rule-based input/output screening; no separate Task 2 fine-tuned adapter is claimed.

The model weights are not owned by this project. The published project model is a LoRA adapter that requires the specified base model.

### Licence considerations

The Qwen Research License is a separate licence from permissive licences such as Apache 2.0 or MIT. Users must read and comply with the official licence terms before using, modifying, redistributing, or deploying the base model.

In particular, do not assume that the model is cleared for commercial deployment. The licence and any applicable usage conditions must be reviewed for the intended use.

## 4. Qwen2.5-7B-Instruct — Evaluation Reference

- **Model family:** Qwen2.5-7B-Instruct
- **Publisher:** Qwen
- **Model family page:** https://huggingface.co/Qwen
- **Recorded download date:** 1 December 2026
- **Use in this project:** Zero-shot comparison only.

The 7B model was used as an additional reference in the evaluation. It was not the base model for the published 3B adapter and was not used for the reported QLoRA training run.

The recorded MeDAL comparison uses 1,500 examples. Its results must therefore not be compared as if it had been evaluated on the complete 4,818-item cleaned test set.

Users must consult the applicable Qwen model licence before using or redistributing this model.

## 5. Project-Created Indian Clinical Test Set

- **Name:** Indian clinical abbreviation test set
- **Size:** 100 items
- **Recorded creation/download date:** 1 December 2026
- **Origin:** Project-created evaluation material.
- **Content:** Common Indian prescription and clinical shorthand, including examples such as BD, OD, TDS, QID, HS and SOS.

The test set was created to examine how the model handles Indian clinical shorthand that may differ from the biomedical literature represented in MeDAL.

**Validation caveat:** 51 of the 100 items are AI-assisted drafts and require manual verification. The set must not be described as a fully clinician-validated benchmark.

The project also includes 480 synthetic Indian-shorthand training examples. An exact-match and five-gram overlap check between these synthetic examples and the 100-item Indian test set found no overlap in the reported audit.

## 6. AI-Assisted Project Material

ChatGPT (OpenAI) was used as an AI assistant during parts of project development, including code review, debugging support, and documentation assistance. The project author remains responsible for checking, running, understanding, and validating the final implementation and reported results.

The Indian clinical test set includes AI-assisted draft material, as disclosed above. It should not be represented as entirely human-authored or clinically validated.

## 7. Dataset and Model Citation

**MeDAL paper:**

Wen, Z., Lu, X. H., and Reddy, S. (2020). *MeDAL: Medical Abbreviation Disambiguation Dataset for Natural Language Understanding Pretraining*. Proceedings of the 3rd Clinical Natural Language Processing Workshop, pages 130–135.

**Qwen2.5:**

Qwen Team. *Qwen2.5 Technical Report*. https://arxiv.org/abs/2412.15115

**MTSamples:**

Tara Boyle, *Medical Transcriptions* dataset, Kaggle. https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions

## 8. Responsible Data Use

This repository documents the sources used for the experiments. It does not grant rights to third-party datasets, abstracts, model weights, or transcription content.

Before reusing the project, users should:

1. Review the original source and licence terms.
2. Preserve required attribution.
3. Check whether the intended use permits redistribution or commercial deployment.
4. Avoid publishing personal or confidential clinical information.
5. Verify all AI-assisted clinical examples before using them in research or evaluation.
