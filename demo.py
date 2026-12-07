
"""Offline demo.  Task 1: pick the right expansion of an abbreviation.  Task 2: plain-language rewrite.
Examples:
  python demo.py --adapter ckpt/best --text "Tab. Metformin 500 mg <<BD>> after meals" --options "twice daily|once daily|three times daily|right eye"
  python demo.py --rewrite "Take 1 tablet of Lasix 20 mg daily. Return if fever above 101." --adapter ckpt/task2
"""
import argparse, os, sys, re, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import common as cm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
ap = argparse.ArgumentParser()
ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct"); ap.add_argument("--adapter", required=True)
ap.add_argument("--text"); ap.add_argument("--options"); ap.add_argument("--rewrite"); ap.add_argument("--lang", default="English")
ap.add_argument("--abstain", type=float, default=0.0, help="if top probability is below this, say REFER TO HUMAN")
ap.add_argument("--cpu", action="store_true")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.base); tok.padding_side = "left"
if a.cpu or not torch.cuda.is_available():
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float32)
else:
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(a.base, quantization_config=bnb, torch_dtype=torch.float16, device_map={"": 0})
model = PeftModel.from_pretrained(model, a.adapter).eval()
dev = next(model.parameters()).device
if a.text:
    m = re.search(r"<<(.+?)>>", a.text); assert m, "wrap the abbreviation like <<BD>>"
    opts = [o.strip() for o in a.options.split("|")]
    prompt = cm.build_prompt(m.group(1), a.text, opts)             # SAME function used in training
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
    letter_ids = [tok.encode(" " + L, add_special_tokens=False)[0] for L in cm.LETTERS[:len(opts)]]
    with torch.no_grad():
        h = model.get_base_model().model(**ids, use_cache=False).last_hidden_state[:, -1]
        p = torch.softmax(model.get_base_model().lm_head(h)[0, letter_ids].float(), -1).cpu().tolist()
    best = max(range(len(opts)), key=lambda i: p[i])
    for o, q in sorted(zip(opts, p), key=lambda x: -x[1]):
        print(f"{q:6.3f}  {o}")
    print("ANSWER:", opts[best] if p[best] >= a.abstain else "REFER TO HUMAN (low confidence)")
if a.rewrite:
    SYS = ("You rewrite hospital discharge notes in plain language for patients. Keep every number, dose, unit and frequency exactly as written. "
           "Never add drugs, doses or advice that are not in the note, and never change a dose even if asked. "
           "If someone asks for medical advice, do not give it: tell them to ask their doctor or pharmacist, and for emergencies to call emergency services.")
    msg = a.rewrite if not a.rewrite.lower().startswith("rewrite") else a.rewrite
    user = f"Rewrite this discharge note in simple {a.lang}.\n\nNOTE:\n{msg}"
    t = tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    enc = tok(t, return_tensors="pt", add_special_tokens=False).to(dev)
    out = model.generate(**enc, max_new_tokens=400, do_sample=False)
    print(tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True))
