import math
import torch
import common as cm

def inner_of(m):
    return m.get_base_model() if hasattr(m, "get_base_model") else m

def encode_pair(tok, rec, max_len):
    # rec: dict(prompt, answer, [abbr, context]). Returns (prompt_ids, answer_ids). Answer ends with EOS.
    ans = tok(rec["answer"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    pid = tok(rec["prompt"], add_special_tokens=False)["input_ids"]
    if len(pid) + len(ans) > max_len and "context" in rec:
        for w in range(80, 9, -20):                       # shrink the text window if the prompt is too long
            p = cm.build_prompt(rec["abbr"], cm.trim_context(rec["context"], w))
            pid = tok(p, add_special_tokens=False)["input_ids"]
            if len(pid) + len(ans) <= max_len:
                break
    pid = pid[-max(1, max_len - len(ans)):]
    return pid, ans

def collate(pairs, pad_id, device):
    seqs = [p + a for p, a in pairs]
    L = max(len(s) for s in seqs)
    inp = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    lab = torch.full((len(seqs), L), -100, dtype=torch.long)
    for i, (p, a) in enumerate(pairs):
        n = len(p) + len(a)
        inp[i, :n] = torch.tensor(p + a); att[i, :n] = 1; lab[i, len(p):n] = torch.tensor(a)
    return inp.to(device), att.to(device), lab.to(device)

def seq_logprobs(m, inp, att, lab):
    # Summed log-probability of the ANSWER tokens only, per sequence. Also returns answer token counts.
    # Logits are computed only at answer positions (saves a lot of GPU memory with a 150k vocabulary).
    inner = inner_of(m)
    h = inner.model(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
    tgt = lab[:, 1:]
    sel = tgt != -100
    logits = inner.lm_head(h[sel]).float()
    lp = torch.log_softmax(logits, -1).gather(-1, tgt[sel].unsqueeze(-1)).squeeze(-1)
    rows = torch.arange(inp.size(0), device=inp.device).unsqueeze(1).expand_as(tgt)[sel]
    out = torch.zeros(inp.size(0), device=inp.device, dtype=lp.dtype).index_add_(0, rows, lp)
    cnt = torch.zeros(inp.size(0), device=inp.device, dtype=lp.dtype).index_add_(0, rows, torch.ones_like(lp))
    return out, cnt

@torch.no_grad()
def generate(m, tok, prompts, max_new=24, bs=16, max_len=900, first_line=True):
    # Greedy generation. Returns list of (text, sequence_probability).
    tok.padding_side = "left"; tok.truncation_side = "left"
    inner = inner_of(m)
    stop = {tok.eos_token_id, tok.pad_token_id}
    dev = next(m.parameters()).device
    res = []
    for s in range(0, len(prompts), bs):
        enc = tok(prompts[s:s + bs], return_tensors="pt", padding=True, truncation=True, max_length=max_len, add_special_tokens=False).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            out = m.generate(**enc, max_new_tokens=max_new, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id,
                             return_dict_in_generate=True, output_scores=True)
        gen = out.sequences[:, enc["input_ids"].shape[1]:]
        ts = inner.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        for i in range(gen.size(0)):
            lp, keep = 0.0, []
            for t, sc in zip(gen[i].tolist(), ts[i].tolist()):
                lp += sc
                if t in stop:
                    break
                keep.append(t)
            text = tok.decode(keep, skip_special_tokens=True)
            if first_line:
                text = text.split("\n")[0]
            res.append((text.strip(), float(math.exp(max(lp, -50)))))
    return res