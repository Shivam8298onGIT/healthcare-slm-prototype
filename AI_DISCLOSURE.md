# AI Tool and Contribution Disclosure

## AI tools used

AI assistants (including Claude and ChatGPT) were used during project development to help plan the workflow, explain concepts, draft and revise notebook/code, troubleshoot implementation issues, and review documentation. I did not treat generated code or explanations as automatically correct: I ran the code, inspected outputs, modified parts of the workflow, and evaluated the resulting model.

Qwen2.5-7B-Instruct was used as the teacher model to generate candidate plain-language rewrite data for Task 2. These generated examples were processed by the project's filtering pipeline before use. Teacher-generated text is synthetic/model-generated and should not be confused with independently authored clinical guidance.

## Work completed by the student

- Selected and developed the project direction: a small language model prototype for medical abbreviation disambiguation, with an experimental plain-language rewriting task.
- Prepared and ran the Kaggle-based data-processing, fine-tuning, and evaluation workflow for the final Qwen2.5-1.5B-Instruct model with a QLoRA adapter.
- Created the project-specific Indian clinical shorthand test set and safety/red-team prompts, with AI assistance during development.
- Ran model comparisons and evaluations, examined failure cases, and prepared the project results and documentation.
- Reviewed and modified AI-assisted code and notebook content as part of implementation.

## Limits of the contribution and audit

AI assistance was substantial, particularly for planning, code drafting, debugging, and documentation. The project should therefore be described as student-directed work developed with AI assistance, not as code written entirely from scratch without AI.

Some audit artifacts are incomplete. In particular, the repository's sample audit contains blank manual-review fields, and the Indian test-set label-note field is not fully populated. I therefore do **not** claim that a complete independent manual audit or complete written rationale for every test-set label was finished. Any statements about manual review should be limited to the specific items actually reviewed.

## Model and safety responsibility

The final abbreviation-disambiguation model is based on Qwen/Qwen2.5-1.5B-Instruct with a QLoRA adapter. Qwen/Qwen2.5-7B-Instruct was used as the Task 2 teacher model; it is not the final deployed model.

This work is an academic research prototype, not a medical device. Its outputs are not intended for diagnosis, treatment, prescribing, or dose decisions. Model outputs and generated rewrites require qualified human review. The measured weaknesses and red-team failures are documented in the model card and evaluation reports.

## Reproducibility and explanation

I am responsible for understanding and explaining the project decisions, data preparation, training configuration, evaluation methodology, results, and limitations. AI-generated code or text may be present in the repository and has been reviewed and modified during development; this disclosure does not imply that every line was independently authored by me.
