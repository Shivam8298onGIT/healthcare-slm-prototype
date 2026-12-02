
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = "models/adapters/medal-qwen2.5-1.5b/final"

def main():
    print("Healthcare SLM - Clinical Abbreviation Demo")
    print("Loading local model files. No external inference API is used.")

    if not torch.cuda.is_available():
        raise RuntimeError("This demo requires a CUDA GPU for 4-bit inference.")

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL, local_files_only=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quant_config,
        device_map="auto",
        local_files_only=True
    )

    model = PeftModel.from_pretrained(
        model, ADAPTER, local_files_only=True
    )
    model.eval()

    print("\nModel loaded.")
    print("Enter a biomedical sentence containing an abbreviation.")
    print("Type 'exit' to quit.\n")

    while True:
        sentence = input("Clinical text: ").strip()

        if sentence.lower() == "exit":
            break
        if not sentence:
            continue

        messages = [
            {
                "role": "system",
                "content": (
                    "Resolve the target clinical or biomedical abbreviation "
                    "using only the provided context. Return its most likely "
                    "expansion. If context is insufficient, say uncertain. "
                    "Do not provide diagnosis or treatment advice."
                )
            },
            {
                "role": "user",
                "content": sentence
            }
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False
            )

        answer = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )

        print("Model output:", answer)
        print("Reminder: Requires clinician verification.\n")


if __name__ == "__main__":
    main()
