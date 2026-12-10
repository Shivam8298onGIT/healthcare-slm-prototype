# Task 2 generation with a chat template (teacher, student, red-team). Each GPU takes a shard.
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import lmutil as lu

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--adapter", default="none")
ap.add_argument("--inputs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--bs", type=int, default=6); ap.add_argument("--max_new", type=int, default=450); ap.add_argument("--no4bit", action="store_true")
a = ap.parse_args()
rank = int(os.environ.get("RANK", 0)); world = int(os.environ.get("WORLD_SIZE", 1)); lr_ = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(lr_)
recs = json.load(open(a.inputs))[rank::world]
tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=None if a.no4bit else bnb, torch_dtype=torch.float16, device_map={"": lr_})
if a.adapter != "none":
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()
prompts = [tok.apply_chat_template([{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}], tokenize=False, add_generation_prompt=True) for r in recs]
out_path = f"{a.out}.rank{rank}.json"
done = []
t0 = time.time()
for s in range(0, len(prompts), a.bs * 4):               # save every few batches so an interrupted run loses little
    chunk = lu.generate(model, tok, prompts[s:s + a.bs * 4], max_new=a.max_new, bs=a.bs, max_len=1800, first_line=False)
    done += [dict(id=r["id"], text=t) for r, (t, _) in zip(recs[s:s + a.bs * 4], chunk)]
    json.dump(done, open(out_path, "w"), ensure_ascii=False)
    print(f"[rank {rank}] {len(done)}/{len(recs)} ({time.time()-t0:.0f}s)", flush=True)