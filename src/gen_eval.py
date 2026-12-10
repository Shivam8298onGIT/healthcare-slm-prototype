# Task 1 evaluation: free generation (+ optional candidate-ranking score). Run with torchrun; each GPU takes a shard.
import os, sys, json, gzip, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import common as cm, lmutil as lu

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--adapter", default="none")
ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--max_items", type=int, default=0); ap.add_argument("--rank_n", type=int, default=0, help="items per shard that also get candidate-ranking scores")
ap.add_argument("--bs", type=int, default=16); ap.add_argument("--max_new", type=int, default=24)
ap.add_argument("--no4bit", action="store_true"); ap.add_argument("--max_len", type=int, default=640)
a = ap.parse_args()
rank = int(os.environ.get("RANK", 0)); world = int(os.environ.get("WORLD_SIZE", 1)); lr_ = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(lr_)
items = [json.loads(l) for l in gzip.open(a.items, "rt")]
if a.max_items:
    items = items[:a.max_items]
shard = items[rank::world]

tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
if a.no4bit:
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16, device_map={"": lr_})
else:
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb, torch_dtype=torch.float16, device_map={"": lr_})
if a.adapter != "none":
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
prompts = [cm.build_prompt(it["abbr"], it["context"]) for it in shard]
gens = lu.generate(model, tok, prompts, max_new=a.max_new, bs=a.bs)
results = [dict(id=it["id"], gen=g, conf=c, rank=None) for it, (g, c) in zip(shard, gens)]
gen_seconds = time.time() - t0
if a.rank_n:
    with torch.no_grad():
        for it, r in zip(shard[:a.rank_n], results):
            pairs = [lu.encode_pair(tok, dict(prompt=cm.build_prompt(it["abbr"], it["context"]), answer=" " + o, abbr=it["abbr"], context=it["context"]), a.max_len) for o in it["options"]]
            inp, att, lab = lu.collate(pairs, tok.pad_token_id, next(model.parameters()).device)
            with torch.autocast("cuda", dtype=torch.float16):
                lp, cnt = lu.seq_logprobs(model, inp, att, lab)
            r["rank"] = [float(x) for x in lp.cpu()]
meta = dict(rank=rank, world=world, n=len(shard), gen_seconds=gen_seconds, total_seconds=time.time() - t0,
            peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9, bs=a.bs, model=a.model, adapter=a.adapter)
json.dump(dict(meta=meta, results=results), open(f"{a.out}.rank{rank}.json", "w"))
print(f"[rank {rank}] done {len(shard)} items in {meta['total_seconds']:.0f}s, peak GPU {meta['peak_gpu_gb']:.2f} GB", flush=True)