# QLoRA fine-tuning on one or two GPUs (DistributedDataParallel). Loss only on the ANSWER tokens.
# Task 1: prompt = abbreviation in context, answer = its expansion (free generation, no options shown).
# Task 2: prompt = chat-formatted instruction, answer = plain-language rewrite.
import os, sys, json, gzip, math, time, random, argparse, shutil
from datetime import timedelta
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.distributed as dist
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, set_peft_model_state_dict
from safetensors.torch import load_file
import common as cm, lmutil as lu

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--train", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--val_items", default="none"); ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--micro_bs", type=int, default=4); ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--warmup", type=float, default=0.03)
ap.add_argument("--lora_r", type=int, default=32); ap.add_argument("--lora_alpha", type=int, default=64)
ap.add_argument("--max_len", type=int, default=512); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--save_every", type=int, default=150); ap.add_argument("--eval_every", type=int, default=300); ap.add_argument("--eval_n", type=int, default=300)
ap.add_argument("--timing_steps", type=int, default=0); ap.add_argument("--overfit", type=int, default=0); ap.add_argument("--overfit_epochs", type=int, default=10)
ap.add_argument("--hub_prefix", default="ckpt"); ap.add_argument("--no_resume", action="store_true")
a = ap.parse_args()

rank = int(os.environ.get("RANK", 0)); world = int(os.environ.get("WORLD_SIZE", 1)); lr_ = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(lr_)
if world > 1:
    dist.init_process_group("nccl", timeout=timedelta(hours=6))
def log(*x):
    if rank == 0:
        print(*x, flush=True)

random.seed(a.seed); torch.manual_seed(a.seed)
recs = [json.loads(l) for l in open(a.train)]
if a.overfit:
    recs = recs[:a.overfit]; a.accum = 1
tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
base = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb, torch_dtype=torch.float16, device_map={"": lr_})
base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
pm = get_peft_model(base, cfg)                    # same seed on every rank -> identical LoRA init
if rank == 0:
    pm.print_trainable_parameters()
torch.manual_seed(a.seed + 1000 * rank)

class LossModule(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, inp, att, lab):
        lp, cnt = lu.seq_logprobs(self.m, inp, att, lab)
        return -lp.sum(), cnt.sum()
lm = LossModule(pm)
if world > 1:
    lm._ddp_params_and_buffers_to_ignore = [n for n, p in lm.named_parameters() if not p.requires_grad] + [n for n, _ in lm.named_buffers()]
    ddp = torch.nn.parallel.DistributedDataParallel(lm, device_ids=[lr_], find_unused_parameters=False, broadcast_buffers=False)
else:
    ddp = lm
params = [p for p in pm.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
scaler = torch.amp.GradScaler("cuda")

EFF = a.micro_bs * a.accum * world
spe = max(1, len(recs) // EFF)
epochs = a.overfit_epochs if a.overfit else a.epochs
total = spe * epochs
log(f"records={len(recs)} | EFFECTIVE BATCH = micro {a.micro_bs} x accum {a.accum} x {world} GPU(s) = {EFF} | steps/epoch={spe} total steps={total}")

os.makedirs(a.out, exist_ok=True)
step, best, hist = 0, -1.0, []
sp = f"{a.out}/last/state.pt"
if os.path.exists(sp) and not a.no_resume and not a.timing_steps and not a.overfit:
    adapter_path = f"{a.out}/last/adapter_model.safetensors"
    if not os.path.isfile(adapter_path):
        raise RuntimeError(f"Checkpoint state exists but adapter is missing: {adapter_path}")
    st = torch.load(sp, map_location=f"cuda:{lr_}", weights_only=False)
    if st.get("train_records") != len(recs):
        raise RuntimeError("Checkpoint training-record count differs from current data. Do not resume on changed data.")
    if st.get("total_steps") != total:
        raise RuntimeError("Checkpoint total_steps differs from current training config. Keep epochs/batch/data unchanged to resume.")
    set_peft_model_state_dict(pm, load_file(adapter_path))
    opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
    step, best, hist = st["step"], st["best"], st["hist"]
    log(f"RESUMED from step {step}/{total} using adapter + optimizer + scaler state")
elif os.path.isdir(f"{a.out}/last") and not a.no_resume and not a.timing_steps and not a.overfit:
    log("WARNING: incomplete last checkpoint folder found without state.pt; starting a fresh run.")
warm = max(1, int(a.warmup * total))
lr_at = lambda s: a.lr * (s + 1) / warm if s < warm else a.lr * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))

def to_recs_from_items(path, n):
    its = [json.loads(l) for l in gzip.open(path, "rt")]
    its = [i for i in its if i.get("in_cands")][:n]
    return [dict(prompt=cm.build_prompt(i["abbr"], i["context"]), answer=" " + i["options"][i["gold"]]) for i in its]

def eval_em(eval_recs):
    # exact match (after normalisation) of greedy generation, on rank 0 only
    pm.eval()
    gens = lu.generate(pm, tok, [r["prompt"] for r in eval_recs], max_new=24, bs=16)
    em = sum(cm.canon_key(g) == cm.canon_key(r["answer"]) for (g, _), r in zip(gens, eval_recs)) / max(1, len(eval_recs))
    pm.train()
    return em

def hub_push(name):
    tokn, repo = os.environ.get("HF_TOKEN"), os.environ.get("HF_REPO")
    if not (tokn and repo):
        return
    try:
        from huggingface_hub import HfApi
        HfApi(token=tokn).upload_folder(folder_path=f"{a.out}/{name}", repo_id=repo, path_in_repo=f"{a.hub_prefix}_{name}", commit_message=f"{name} step {step}")
    except Exception as e:
        print("hub push failed (training continues):", str(e)[:120], flush=True)

def save(name):
    # Write to a temporary directory first. Only replace the previous checkpoint
    # after both adapter weights and optimizer/training state are fully written.
    final_dir = f"{a.out}/{name}"
    tmp_dir = f"{a.out}/{name}.tmp"
    old_dir = f"{a.out}/{name}.previous"
    if os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir, exist_ok=True)
    pm.save_pretrained(tmp_dir)
    if name == "last":
        state_tmp = f"{tmp_dir}/state.pt.tmp"
        torch.save(
            dict(step=step, opt=opt.state_dict(), scaler=scaler.state_dict(),
                 best=best, hist=hist, seed=a.seed, total_steps=total,
                 train_records=len(recs)),
            state_tmp
        )
        os.replace(state_tmp, f"{tmp_dir}/state.pt")
    if os.path.isdir(old_dir):
        shutil.rmtree(old_dir)
    if os.path.isdir(final_dir):
        os.replace(final_dir, old_dir)
    os.replace(tmp_dir, final_dir)
    if os.path.isdir(old_dir):
        shutil.rmtree(old_dir)
    # Upload only after the local checkpoint is complete.
    hub_push(name)

val_recs = to_recs_from_items(a.val_items, a.eval_n) if (a.val_items != "none" and rank == 0 and not a.overfit) else []
pm.train(); t0 = time.time(); s0 = step; cur = -1; perm = None
end = total if not a.timing_steps else min(total, a.timing_steps)
while step < end:
    ep, j = divmod(step, spe)
    if ep != cur:
        perm = list(range(len(recs))); random.Random(a.seed + ep).shuffle(perm); cur = ep
    idx = perm[j * EFF:(j + 1) * EFF][rank::world]
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    tot = 0.0
    for k in range(a.accum):
        sub = idx[k * a.micro_bs:(k + 1) * a.micro_bs]
        pairs = [lu.encode_pair(tok, recs[i], a.max_len) for i in sub]
        inp, att, lab = lu.collate(pairs, tok.pad_token_id, f"cuda:{lr_}")
        sync = (k == a.accum - 1) or world == 1
        ctx = torch.autocast("cuda", dtype=torch.float16)
        with ctx:
            if sync:
                ls, nt = ddp(inp, att, lab)
            else:
                with ddp.no_sync():
                    ls, nt = ddp(inp, att, lab)
            loss = ls / nt.clamp(min=1) / a.accum
        scaler.scale(loss).backward(); tot += loss.item()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    step += 1; hist.append((step, round(tot, 4)))
    if step % 10 == 0 or step == end:
        el = time.time() - t0; sps = (step - s0) * EFF / max(el, 1e-9)
        log(f"step {step}/{total} loss {tot:.4f} lr {lr_at(step-1):.2e} | {sps:.2f} samples/s (all GPUs) | {el/60:.1f} min | ETA {(total-step)*EFF/max(sps,1e-9)/3600:.2f} h")
    if a.timing_steps or a.overfit:
        continue
    if val_recs and rank == 0 and (step % a.eval_every == 0 or step == total):
        em = eval_em(val_recs); log(f"   VALIDATION exact-match at step {step}: {em:.4f} (best so far {max(best, em):.4f})")
        if em > best:
            best = em; save("best")
    if rank == 0 and (step == 1 or step % a.save_every == 0 or step == total):
        save("last")
if a.timing_steps:
    log(f"TIMING samples_per_sec={(step - s0) * EFF / (time.time() - t0):.3f} peak_mem_gb={torch.cuda.max_memory_allocated()/1e9:.2f} effective_batch={EFF}")
elif a.overfit:
    if rank == 0:
        em = eval_em([dict(prompt=r["prompt"], answer=r["answer"]) for r in recs]); log(f"OVERFIT_ACC={em:.4f}")
else:
    if rank == 0:
        json.dump(hist, open(f"{a.out}/loss_history.json", "w")); log(f"FINISHED step {step}/{total} best_val_em={best:.4f}")
if world > 1:
    dist.barrier(); dist.destroy_process_group()