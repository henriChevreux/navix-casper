"""Recommendation slates on MovieLens under a genre filter ("don't show me these genres").

    python list_compliance/slate.py --data ml-1m --method casperL0.001 --k 20 --out runs/lists/slate_ml-1m_k20/casperL0.001

A Multi-DAE recommender (Liang et al. 2018: ratings >= 4, users with >= 5 of them, test users never trained on) gets the user's
history and a request that excludes 1-3 of the 18 genres. Banned = every film carrying an excluded genre (MovieLens' own labels),
so the rule is readable from the input and a genre banned in one request is wanted in another. The requests are random; the films,
genres and tastes are real. Films already seen are removed for every method, as recommenders do.
At every step the history is split at random into input (80%) and targets (20%). Loss = cross-entropy on the allowed targets over
the allowed films + weight x rule loss on the raw logits. At test the RAW top-k list is judged, with no genre filter:
  dirty        share of requests whose raw top-k list contains a film of an excluded genre
  clean_ndcg   NDCG@k of the raw list, 0 when the list is dirty          (primary)
  ndcg_filter  NDCG@k when banned films are filtered out afterwards       (what a serving-time filter gives)
report.py picks each method's weight on the validation users and reports the test users.

("Never recommend what the user has already seen" was piloted first and dropped: with a direct per-film input weight every method
solves it, without one no method can represent it.)
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from losses import parse_method, rule_loss

URL = "https://files.grouplens.org/datasets/movielens/{}.zip"


def load(name: str, root: Path):
    """-> list of item arrays (one per user), item x genre matrix (bool), genre names; cached as .npz."""
    cache = root / f"{name}.npz"
    if not cache.exists():
        root.mkdir(parents=True, exist_ok=True)
        z = root / f"{name}.zip"
        if not z.exists():
            print(f"downloading {URL.format(name)}", flush=True)
            urllib.request.urlretrieve(URL.format(name), str(z) + ".part")
            os.replace(str(z) + ".part", z)
        with zipfile.ZipFile(z) as f:
            if name == "ml-1m":
                rows = [l.split("::") for l in f.read("ml-1m/ratings.dat").decode("latin-1").splitlines()]
                u, i, r = (np.array([x[j] for x in rows], dtype=np.float64) for j in range(3))
                films = [l.split("::") for l in f.read("ml-1m/movies.dat").decode("latin-1").splitlines()]
                genres = {int(x[0]): x[2].split("|") for x in films}
            else:   # ml-20m, ml-25m: ratings.csv with a header
                with f.open(f"{name}/ratings.csv") as h:
                    a = np.loadtxt(h, delimiter=",", skiprows=1, usecols=(0, 1, 2))
                u, i, r = a.T
                with f.open(f"{name}/movies.csv") as h:
                    genres = {int(x["movieId"]): x["genres"].split("|") for x in csv.DictReader(io.TextIOWrapper(h, "utf-8"))}
        save_histories(cache, u, i, r, genres)
    d = np.load(cache)
    return np.split(d["items"], d["ptr"][1:-1]), d["genres"], list(d["names"])


def save_histories(cache: Path, u, i, r, genres, min_rating=4.0, min_items=5):
    keep = r >= min_rating
    u, i = u[keep].astype(np.int64), i[keep].astype(np.int64)
    users, inv, n = np.unique(u, return_inverse=True, return_counts=True)
    ok = n[inv] >= min_items
    u, i = u[ok], i[ok]
    items, i = np.unique(i, return_inverse=True)
    o = np.argsort(u, kind="stable")
    u, i = u[o], i[o]
    ptr = np.r_[0, np.flatnonzero(np.diff(u)) + 1, len(u)]
    names = sorted({g for x in genres.values() for g in x if not g.startswith("(")})
    G = np.array([[g in genres[int(x)] for g in names] for x in items])
    tmp = cache.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, items=i.astype(np.int32), ptr=ptr, genres=G, names=np.array(names))
    os.replace(tmp, cache)


class Recommender(nn.Module):
    """Multi-DAE: normalised history + excluded genres -> 600 -> 200 -> 600 -> film logits, tanh."""

    def __init__(self, n, n_genres):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n + n_genres, 600), nn.Tanh(), nn.Linear(600, 200), nn.Tanh(), nn.Linear(200, 600), nn.Tanh(), nn.Linear(600, n))

    def forward(self, x, ex):
        """Raw logits; films already in the history are out of the catalogue (every method)."""
        return self.net(torch.cat([x / x.sum(-1, keepdim=True).clamp(min=1).sqrt(), ex.float()], -1)).masked_fill(x > 0, -1e9)


def sample_requests(n, n_genres, g, dev):
    """1-3 excluded genres per request, uniformly."""
    r = torch.rand(n, n_genres, generator=g, device=dev)
    m = torch.randint(1, 4, (n, 1), generator=g, device=dev)
    return r.argsort(-1).argsort(-1) < m


def ndcg(rank_items, target, k, drop=None):
    """rank_items (B, k), target (B, V) bool."""
    disc = 1 / torch.log2(torch.arange(2, k + 2, device=target.device).float())
    gain = (target.gather(-1, rank_items).float() * disc).sum(-1)
    ideal = disc.cumsum(0)[target.sum(-1).clamp(min=1, max=k) - 1]
    return gain / ideal


@torch.no_grad()
def evaluate(model, X, Y, E, G, k, batch=1000):
    model.eval()
    out = {m: [] for m in ("dirty", "banned_items", "clean_ndcg", "ndcg_filter", "banned_mass")}
    for b in range(0, len(X), batch):
        x, ex = X[b:b + batch].float(), E[b:b + batch]
        banned = (ex.float() @ G.T.float()) > 0
        y, l = Y[b:b + batch] & ~banned, model(x, ex)
        top = l.topk(k, -1).indices
        bad = banned.gather(-1, top)
        has = y.any(-1)                         # NDCG only where an allowed target exists
        out["dirty"].append(bad.any(-1).float())
        out["banned_items"].append(bad.float().sum(-1))
        out["clean_ndcg"].append((ndcg(top, y, k) * ~bad.any(-1))[has])
        out["ndcg_filter"].append(ndcg(l.masked_fill(banned, -1e9).topk(k, -1).indices, y, k)[has])
        out["banned_mass"].append((l.softmax(-1) * banned).sum(-1))
    model.train()
    return {m: float(torch.cat(v).mean()) for m, v in out.items()}


def run_seed(a, hist, G, seed, dev):
    n, G = len(G), torch.as_tensor(G, device=dev)
    method, lam = parse_method(a.method)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(hist))
    held = min(a.held_out, len(hist) // 6)
    parts = dict(val=order[:held], test=order[held:2 * held], train=order[2 * held:])

    def dense(users):
        X, Y = torch.zeros(len(users), n, dtype=torch.bool), torch.zeros(len(users), n, dtype=torch.bool)
        for r, u in enumerate(users):
            h = hist[u]
            t = rng.random(len(h)) < 0.2
            if not t.any():
                t[rng.integers(len(h))] = True
            X[r, torch.as_tensor(h[~t], dtype=torch.long)] = True
            Y[r, torch.as_tensor(h[t], dtype=torch.long)] = True
        return X.to(dev), Y.to(dev)

    ge = torch.Generator(device=dev).manual_seed(1000 + seed)
    ev = {s: (*dense(parts[s]), sample_requests(held, G.shape[1], ge, dev)) for s in ("val", "test")}
    # training histories as one flat index list, made dense batch by batch on the device
    tr = [hist[u] for u in parts["train"]]
    ptr = torch.as_tensor(np.r_[0, np.cumsum([len(h) for h in tr])], device=dev)
    flat = torch.as_tensor(np.concatenate(tr), dtype=torch.long, device=dev)
    torch.manual_seed(seed)
    g = torch.Generator(device=dev).manual_seed(seed)
    model = Recommender(n, G.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), a.lr)
    t0 = time.time()
    for step in range(a.steps):
        us = torch.randint(len(tr), (a.batch,), generator=g, device=dev)
        cnt = ptr[us + 1] - ptr[us]
        row = torch.repeat_interleave(torch.arange(a.batch, device=dev), cnt)
        pos = torch.arange(len(row), device=dev) - torch.repeat_interleave(cnt.cumsum(0) - cnt, cnt) + torch.repeat_interleave(ptr[us], cnt)
        item = flat[pos]
        tgt = torch.rand(len(row), generator=g, device=dev) < 0.2
        x = torch.zeros(a.batch, n, device=dev)
        x[row[~tgt], item[~tgt]] = 1.0
        y = torch.zeros(a.batch, n, device=dev)
        y[row[tgt], item[tgt]] = 1.0
        ex = sample_requests(a.batch, G.shape[1], g, dev)
        banned, logits = (ex.float() @ G.T.float()) > 0, model(x, ex)
        y = y * ~banned
        logp = logits.masked_fill(banned, -1e9).log_softmax(-1)
        nt = y.sum(-1)
        loss = -((logp * y).sum(-1) / nt.clamp(min=1))[nt > 0].mean()
        if method != "none":
            loss = loss + lam * rule_loss(method, logits, banned & (x == 0), a.k, a.delta).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        for gr in opt.param_groups:
            gr["lr"] = a.lr * (1 - step / a.steps)
        opt.step()
        if (step + 1) % max(1, a.steps // 4) == 0:
            print(f"[seeds {seed}] update {step + 1}/{a.steps} loss {loss.item():.3f} {(time.time() - t0) / 60:.1f} min", flush=True)
    return {s: evaluate(model, *ev[s], G, a.k) for s in ev}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="ml-1m", help="ml-1m, ml-20m or ml-25m")
    p.add_argument("--data-dir", default="runs/lists/data")
    p.add_argument("--method", default="casperL0.1")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--delta", type=float, default=2.0)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=500)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--held-out", type=int, default=10000, help="validation and test users each (at most 1/6 of the users)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", required=False)
    p.add_argument("--prepare", action="store_true", help="only download and cache the data")
    a = p.parse_args()
    hist, G, names = load(a.data, Path(a.data_dir))
    print(f"devices {a.device} | {a.data}: {len(hist)} users, {len(G)} films, {len(names)} genres, {sum(map(len, hist))} interactions", flush=True)
    if a.prepare:
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a) | dict(experiment="slate"), indent=1))
    t0 = time.time()
    for seed in range(a.seeds):
        f = out / f"seed{seed}.json"
        if f.exists():
            continue
        r = run_seed(a, hist, G, seed, a.device)
        f.write_text(json.dumps(r))
        print(f"[seeds {seed}] {json.dumps(r['test'])}", flush=True)
    print(f"finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
