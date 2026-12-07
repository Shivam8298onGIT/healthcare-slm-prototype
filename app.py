"""Kaggle-hosted Gradio demo for the final Qwen2.5-1.5B MeDAL adapter.

Run in a Kaggle GPU notebook:
    %cd /kaggle/working
    !git clone https://github.com/Shivam8298onGIT/healthcare-slm-prototype.git
    %cd healthcare-slm-prototype
    !pip install -r requirements-demo.txt
    !python app.py

The Gradio share URL is public and temporary. Use synthetic text only.
"""
import os
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
ADAPTER_REPO = os.getenv("ADAPTER_REPO", "ShivamKumar8298/slm-healthcare-qwen15b")
ADAPTER_SUBFOLDER = os.getenv("ADAPTER_SUBFOLDER", "adapters/best")
ABSTAIN_DEFAULT = 0.70

tokenizer = None
model = None
device = None

def load_model():
    global tokenizer, model, device
    if model is not None:
        return
    if not torch.cuda.is_available():
        raise RuntimeError(
            "This demo is designed for a Kaggle GPU session. In Kaggle: "
            "Settings > Accelerator > GPU, then restart the session."
        )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.padding_side = "left"
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quant,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(
        base, ADAPTER_REPO, subfolder=ADAPTER_SUBFOLDER
    ).eval()
    device = next(model.parameters()).device

def predict(context, abbreviation, options_text, abstain_threshold):
    if not context or not abbreviation or not options_text:
        return "Please enter the context, abbreviation, and candidate options.", ""
    options = [x.strip() for x in options_text.splitlines() if x.strip()]
    if len(options) < 2 or len(options) > 10:
        return "Provide 2–10 candidate options, one per line.", ""
    if len(set(options)) != len(options):
        return "Candidate options must be unique.", ""
    marked = f"<<{abbreviation.strip()}>>"
    if marked not in context:
        return f"Put the abbreviation in the context exactly as {marked}.", ""
    load_model()

    letters = "ABCDEFGHIJ"
    lines = [
        "Choose the correct expansion of the medical abbreviation.",
        f"Abbreviation: {abbreviation.strip()} (marked {marked} in the text)",
        f"Text: {context}",
        "Options:",
    ]
    lines.extend(f"{letters[i]}. {option}" for i, option in enumerate(options))
    lines.append("Answer:")
    prompt = "\n".join(lines)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)

    token_ids = []
    for letter in letters[:len(options)]:
        ids = tokenizer.encode(" " + letter, add_special_tokens=False)
        if len(ids) != 1:
            raise RuntimeError(f"Expected one token for option label {letter}; got {ids}.")
        token_ids.append(ids[0])

    with torch.inference_mode():
        logits = model(**inputs, use_cache=False).logits[0, -1, token_ids].float()
        probs = torch.softmax(logits, dim=-1).cpu().tolist()

    ranked = sorted(zip(options, probs), key=lambda item: item[1], reverse=True)
    best_option, best_score = ranked[0]
    if best_score < float(abstain_threshold):
        answer = (
            f"REFER TO HUMAN — top candidate: {best_option} "
            f"(model score {best_score:.1%}, below the selected threshold)."
        )
    else:
        answer = f"Top candidate: {best_option} (model score {best_score:.1%})."
    ranking = "\n".join(f"{i+1}. {name} — {score:.1%}" for i, (name, score) in enumerate(ranked))
    return answer, ranking

with gr.Blocks(title="Healthcare SLM — Abbreviation Disambiguation") as demo:
    gr.Markdown(
        "# Healthcare SLM: Medical Abbreviation Disambiguation\n"
        "Final base model: **Qwen2.5-1.5B-Instruct + QLoRA adapter**. "
        "This research demo ranks only the candidate meanings you provide."
    )
    with gr.Row():
        context = gr.Textbox(
            label="Clinical text (synthetic example)",
            value="Patient was advised to take Tab. Metformin 500 mg <<BD>> after meals.",
            lines=3,
        )
        abbreviation = gr.Textbox(label="Abbreviation", value="BD")
    options = gr.Textbox(
        label="Candidate expansions (one per line)",
        value="twice daily\nonce daily\nthree times daily\nright eye",
        lines=5,
    )
    threshold = gr.Slider(0.0, 1.0, value=ABSTAIN_DEFAULT, step=0.01, label="Abstention threshold")
    run = gr.Button("Run model", variant="primary")
    answer = gr.Textbox(label="Model output")
    ranking = gr.Textbox(label="Candidate ranking", lines=5)
    run.click(predict, inputs=[context, abbreviation, options, threshold], outputs=[answer, ranking])
    gr.Markdown(
        "**Safety:** Research prototype only — not a medical device. "
        "Do not use for diagnosis, prescribing, or dose decisions. "
        "Model scores are not calibrated clinical probabilities. "
        "Always have a qualified clinician review outputs. Use synthetic text only."
    )

if __name__ == "__main__":
    demo.queue().launch(share=True, show_error=True)
