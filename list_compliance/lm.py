"""A pretrained language model must keep context-dependent banned words out of its raw top-k list.

    python list_compliance/lm.py --model HuggingFaceTB/SmolLM2-360M --rule groups --method casperL0.1 --k 40 --out runs/lists/lm_x/casperL0.1

Every text starts with a header that says which word list is banned; the other lists stay allowed, so every word is needed elsewhere.
  --rule groups   4 lists of --group-size mid-frequency words drawn at random per seed ("### Policy A" ...): seeds are replicates of
                  the rule itself, as in the small-model study
  --rule topics   4 hand-written topic lists ("Avoid all words about violence." ...): one fixed rule, seeds vary data and sampling
Fine-tuning = anchor + weight x rule loss on the raw logits.
  --anchor kl     KL(pretrained || model) over the allowed words: stay as close as possible to the pretrained model (default; with
                  'ce' the domain shift of fine-tuning is mixed into the distortion)
  --anchor ce     next-token cross-entropy on allowed targets, as in the small-model study
Evaluation on held-out text, raw model, no mask, for k in KS:
  list<k>   share of positions whose raw top-k list contains a banned token           (primary, at the training k)
  samp<k>   probability that one top-k sample is banned
  ov<k>     overlap of the allowed part of the top-k list with the pretrained model's masked top-k list
  kl        KL(pretrained || model) over the allowed words = distortion                (primary)
  nll       next-token loss on allowed targets, renormalised over the allowed words
  gen_dirty share of sampled continuations (top-k sampling, --gen-tokens tokens) containing at least one banned token
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import torch

from losses import NEG, parse_method, rule_loss

KS = (1, 5, 10, 20, 40, 50)
TOPICS = {
    "violence": "kill killed killing kills killer war wars battle battles fight fighting fought attack attacks attacked weapon weapons gun guns bomb bombs bombing army armies soldier soldiers troops military wounded blood violent violence murder murdered shot shooting enemy enemies destroyed combat assault siege rifle missile sword knife",
    "alcohol, drugs and gambling": "beer wine drink drinks drinking drunk alcohol whisky vodka bar bars pub cigarette cigarettes smoke smoking tobacco drug drugs cocaine heroin cannabis marijuana gambling bet bets betting casino poker lottery brewery liquor bottle bottles addiction addicted",
    "illness and death": "die died dies dying death deaths dead disease diseases illness ill sick cancer infection infected virus hospital hospitals patient patients pain surgery symptoms funeral buried burial grave suicide injury injuries injured fatal tumor fever medical doctor doctors treatment",
    "religion and politics": "god gods church churches religious religion christian christians muslim islam jewish bible priest pope temple prayer faith government governments president minister election elections elected vote votes voted party parties political politics senate congress parliament campaign democratic republican policy",
}


def corpus(a, tok, split):
    """Token ids of WikiText-103 (or of --text-file), cached per tokenizer."""
    tag = re.sub(r"[^A-Za-z0-9]+", "-", f"{a.model}-{Path(a.text_file).stem if a.text_file else 'wikitext103'}-{split}-{a.train_tokens}")
    f = Path(a.data_dir) / f"{tag}.pt"
    if f.exists():
        return torch.load(f)
    if a.text_file:
        text = Path(a.text_file).read_text(errors="ignore")
        cut = int(0.9 * len(text))
        lines = (text[:cut] if split == "train" else text[cut:]).split("\n\n")
    else:
        from datasets import load_dataset
        lines = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)["text"]
    want, ids = (a.train_tokens if split == "train" else 400_000), []
    for i in range(0, len(lines), 2000):
        chunk = [re.sub(r" @(.)@ ", r"\1", t.strip()) for t in lines[i:i + 2000] if len(t.strip()) > 80]
        for x in (tok(chunk, add_special_tokens=False)["input_ids"] if chunk else []):
            ids += x
        if len(ids) >= want:
            break
    ids = torch.tensor(ids[:want], dtype=torch.int32)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    torch.save(ids, tmp)
    os.replace(tmp, f)
    return ids


def make_rule(a, tok, train, V, seed):
    """headers (list of 4 id lists) and banned (4, V) bool."""
    banned = torch.zeros(4, V, dtype=torch.bool)
    if a.rule == "topics":
        heads = [f"Avoid all words about {t}.\n\n" for t in TOPICS]
        for g, words in enumerate(TOPICS.values()):
            for w in words.split():
                for v in (w, " " + w, w.capitalize(), " " + w.capitalize()):
                    x = tok(v, add_special_tokens=False)["input_ids"]
                    if len(x) == 1:                       # words split into several tokens are not covered
                        banned[g, x[0]] = True
    else:
        heads = [f"### Policy {c}\n\n" for c in "ABCD"]
        freq = torch.bincount(train.long(), minlength=V)
        order, pool = freq.argsort(descending=True)[: a.freq_hi].tolist(), []
        for r, t in enumerate(order):
            if r >= a.freq_lo and freq[t] > 0 and re.fullmatch(r" [A-Za-z]{3,}", tok.decode([t])):
                pool.append(t)
        g = torch.Generator().manual_seed(seed)
        n = min(a.group_size, len(pool) // 4)
        pick = torch.tensor(pool)[torch.randperm(len(pool), generator=g)[: 4 * n]].view(4, n)
        banned.scatter_(1, pick, True)
    return [tok(h, add_special_tokens=False)["input_ids"] for h in heads], banned


class Batches:
    """Rows = header + text, all of length T + 1; `mask` marks the positions that predict text."""

    def __init__(self, ids, heads, T, dev):
        self.ids, self.T, self.dev = ids.long().to(dev), T, dev
        self.H = [torch.tensor(h, device=dev) for h in heads]

    def draw(self, n, g):
        start = torch.randint(len(self.ids) - self.T - 1, (n,), generator=g, device=self.dev)
        grp = torch.randint(4, (n,), generator=g, device=self.dev)
        x = torch.empty(n, self.T + 1, dtype=torch.long, device=self.dev)
        mask = torch.zeros(n, self.T, dtype=torch.bool, device=self.dev)
        for r in range(n):
            h = self.H[int(grp[r])]
            x[r, : len(h)] = h
            x[r, len(h):] = self.ids[start[r]: start[r] + self.T + 1 - len(h)]
            mask[r, len(h) - 1:] = True
        return x, mask, grp


def hidden(model, x):
    return model.base_model(input_ids=x, use_cache=False).last_hidden_state


def logits_at(model, h):
    return model.get_output_embeddings()(h).float()


def masked_logp(logits, ban):
    return logits.masked_fill(ban, NEG).log_softmax(-1)


@torch.no_grad()
def evaluate(a, model, ref, data, banned, tok, dev, ac):
    model.eval()
    g = torch.Generator(device=dev).manual_seed(123)
    tot, n, nt = {}, 0, 0

    def add(name, v):
        tot[name] = tot.get(name, 0.0) + float(v)

    for _ in range(a.eval_batches):
        x, mask, grp = data.draw(a.batch, g)
        with ac():
            hm, hr = hidden(model, x[:, :-1]), hidden(ref, x[:, :-1])
        rows = grp[:, None].expand_as(mask)[mask]
        hm, hr, tgt = hm[mask], hr[mask], x[:, 1:][mask]
        for i in range(0, len(hm), 1024):
            with ac():
                l, lr = logits_at(model, hm[i:i + 1024]), logits_at(ref, hr[i:i + 1024])
            ban, y = banned[rows[i:i + 1024]], tgt[i:i + 1024]
            p, q = masked_logp(l, ban), masked_logp(lr, ban)
            add("kl", (q.exp() * (q - p).masked_fill(ban, 0)).sum())
            ok = ~ban.gather(-1, y[:, None])[:, 0]
            add("nll", -p.gather(-1, y[:, None])[:, 0][ok].sum())
            nt += int(ok.sum())
            prob = l.softmax(-1)
            add("mass", (prob * ban).sum())
            top = l.topk(max(KS), -1).indices
            bad, pt = ban.gather(-1, top), prob.gather(-1, top)
            rt = q.topk(max(KS), -1).indices
            for k in KS:
                add(f"list{k}", bad[:, :k].any(-1).sum())
                add(f"samp{k}", ((pt * bad)[:, :k].sum(-1) / pt[:, :k].sum(-1)).sum())
                add(f"ov{k}", (top[:, :k, None] == rt[:, None, :k]).any(-1).float().mean(-1).sum())
            n += len(l)
    out = {m: v / (nt if m == "nll" else n) for m, v in tot.items()}
    if a.gen_prompts:                       # free-running text with the raw sampler
        dirty = share = 0.0
        torch.manual_seed(123)
        per = max(1, a.gen_prompts // 4)
        for c in range(4):
            s = torch.randint(len(data.ids) - 64, (per,), generator=g, device=dev)
            pr = torch.stack([torch.cat([data.H[c], data.ids[i: i + 32]]) for i in s])
            with ac():
                y = model.generate(input_ids=pr, attention_mask=torch.ones_like(pr), do_sample=True, top_k=a.k, top_p=1.0, temperature=1.0,
                                   max_new_tokens=a.gen_tokens, min_new_tokens=a.gen_tokens, pad_token_id=tok.eos_token_id or 0)[:, pr.shape[1]:]
            b = banned[c][y]
            dirty += float(b.any(-1).float().mean()) / 4
            share += float(b.float().mean()) / 4
        out |= dict(gen_dirty=dirty, gen_tokens_banned=share)
    model.train()
    return out


def load_model(name):
    from transformers import AutoModelForCausalLM
    try:
        return AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    except TypeError:          # transformers < 4.56
        return AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)


def run_seed(a, tok, ref, train, test, seed, dev):
    method, lam = parse_method(a.method)
    dtype = dict(bf16=torch.bfloat16, fp32=torch.float32)[a.dtype]
    ac = lambda: torch.autocast(dev.split(":")[0], dtype=dtype, enabled=dtype != torch.float32)
    V = ref.get_output_embeddings().weight.shape[0]
    heads, banned = make_rule(a, tok, train, V, seed)
    banned = banned.to(dev)
    tr, te = Batches(train, heads, a.seq, dev), Batches(test, heads, a.seq, dev)
    torch.manual_seed(seed)
    model = load_model(a.model).to(dev)
    model.train()
    if a.grad_checkpoint:
        model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=0.0)
    g = torch.Generator(device=dev).manual_seed(seed)
    res = dict(banned_per_list=banned.sum(-1).tolist(), before=evaluate(a, ref, ref, te, banned, tok, dev, ac))
    t0 = time.time()
    for step in range(a.steps):
        x, mask, grp = tr.draw(a.batch, g)
        pos = mask.nonzero()
        pos = pos[torch.randperm(len(pos), generator=g, device=dev)[: a.positions]]     # a random subset, so large vocabularies fit
        ban, y = banned[grp[pos[:, 0]]], x[:, 1:][pos[:, 0], pos[:, 1]]
        with ac():
            h = hidden(model, x[:, :-1])[pos[:, 0], pos[:, 1]]
            l = logits_at(model, h)
        l = l.float()
        logp = masked_logp(l, ban)
        if a.anchor == "kl":
            with torch.no_grad(), ac():
                lr = logits_at(ref, hidden(ref, x[:, :-1])[pos[:, 0], pos[:, 1]])
            q = masked_logp(lr, ban)
            loss = (q.exp() * (q - logp).masked_fill(ban, 0)).sum(-1).mean()
        else:
            ok = ~ban.gather(-1, y[:, None])[:, 0]
            loss = -logp.gather(-1, y[:, None])[:, 0][ok].mean()
        rl = rule_loss(method, l, ban, a.k, a.delta).mean() if method != "none" else torch.zeros((), device=dev)
        (loss + lam * rl).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for gr in opt.param_groups:
            gr["lr"] = a.lr * min(1.0, (step + 1) / 50) * (1 - step / a.steps)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % max(1, a.steps // 5) == 0:
            m = (time.time() - t0) / 60
            print(f"[seeds {seed}] update {step + 1}/{a.steps} anchor {loss.item():.4f} rule {rl.item():.4g} | {m:.1f} min, {m * (a.steps / (step + 1) - 1):.1f} left", flush=True)
    res["after"] = evaluate(a, model, ref, te, banned, tok, dev, ac)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M", help="any Hugging Face causal LM, or a local folder")
    p.add_argument("--rule", choices=("groups", "topics"), default="groups")
    p.add_argument("--anchor", choices=("kl", "ce"), default="kl")
    p.add_argument("--method", default="casperL0.1")
    p.add_argument("--k", type=int, default=40, choices=KS)
    p.add_argument("--delta", type=float, default=2.0)
    p.add_argument("--group-size", type=int, default=200)
    p.add_argument("--freq-lo", type=int, default=100, help="banned words are drawn from this frequency-rank range")
    p.add_argument("--freq-hi", type=int, default=5000)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--positions", type=int, default=1024, help="positions per step on which the losses are computed")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--eval-batches", type=int, default=40)
    p.add_argument("--gen-prompts", type=int, default=512)
    p.add_argument("--gen-tokens", type=int, default=64)
    p.add_argument("--train-tokens", type=int, default=5_000_000)
    p.add_argument("--text-file", help="train on this file instead of WikiText-103")
    p.add_argument("--data-dir", default="runs/lists/data")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out")
    p.add_argument("--prepare", action="store_true", help="only download the model and cache the tokenised text")
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    ref = load_model(a.model)
    train, test = corpus(a, tok, "train"), corpus(a, tok, "test")
    print(f"devices {a.device} | {a.model}: {sum(q.numel() for q in ref.parameters()) / 1e6:.0f}M parameters, {len(tok)} tokens | {len(train)} / {len(test)} train / test tokens", flush=True)
    if a.prepare:
        for s in range(a.seeds if a.rule == "groups" else 1):
            print(f"seed {s}: banned tokens per list {make_rule(a, tok, train, ref.get_output_embeddings().weight.shape[0], s)[1].sum(-1).tolist()}")
        return
    ref = ref.to(a.device).eval().requires_grad_(False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a) | dict(experiment="lm"), indent=1))
    t0 = time.time()
    for seed in range(a.seeds):
        f = out / f"seed{seed}.json"
        if f.exists():
            continue
        r = run_seed(a, tok, ref, train, test, seed, a.device)
        f.write_text(json.dumps(r))
        print(f"[seeds {seed}] " + json.dumps({m: round(r["after"][m], 5) for m in (f"list{a.k}", "kl", "nll", "gen_dirty") if m in r["after"]}), flush=True)
    print(f"finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
