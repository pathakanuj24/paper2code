"""Paper -> Code #01 experiment: do MoE experts specialise on real text?

Tiny word-level language model on Tiny Shakespeare. Its feed-forward layer is the
same sparsely-gated MoE as moe.ipynb (Shazeer et al. 2017): 8 experts, noisy top-2
gating, importance loss (Eq. 6-7). After training we measure, for every word, how
much of its routing goes to each expert, and list each expert's most "owned" words.

run:  .venv/bin/python train_lm.py        -> lm_results.json
"""
import json, math, re, time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).parent
torch.manual_seed(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

# ---------------------------------------------------------------- data (word level, case kept)
DATA = HERE / "data/shakespeare.txt"
if not DATA.exists():   # Tiny Shakespeare (Karpathy, char-rnn)
    import urllib.request
    DATA.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", DATA)
text = DATA.read_text()
toks = re.findall(r"[A-Za-z']+|[.,!?;:]|\n", text)
VOCAB = 6000
common = [w for w, _ in Counter(toks).most_common(VOCAB - 1)]
itos = ["<unk>"] + common
stoi = {w: i for i, w in enumerate(itos)}
ids = torch.tensor([stoi.get(w, 0) for w in toks])
split = int(0.9 * len(ids))
train_ids, val_ids = ids[:split], ids[split:]
print(f"{len(toks):,} tokens, vocab {VOCAB}, device {dev}")


# ---------------------------------------------------------------- the MoE from the notebook
class NoisyTopKGate(nn.Module):
    def __init__(self, d, n_experts, k):
        super().__init__()
        self.k = k
        self.w_g = nn.Linear(d, n_experts, bias=False)
        self.w_noise = nn.Linear(d, n_experts, bias=False)

    def forward(self, x):
        h = self.w_g(x)                                                                # Eq. 4: score
        if self.training: h = h + torch.randn_like(h) * F.softplus(self.w_noise(x))   # + noise
        top_v, top_i = h.topk(self.k, dim=-1)                                          # Eq. 5: keep top k
        return F.softmax(torch.full_like(h, -torch.inf).scatter(-1, top_i, top_v), dim=-1)  # Eq. 3


class MoE(nn.Module):
    def __init__(self, d, hidden, n_experts=8, k=2):
        super().__init__()
        self.gate = NoisyTopKGate(d, n_experts, k)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, d)) for _ in range(n_experts))

    def forward(self, x):                       # x: (N, d)
        g = self.gate(x)
        y = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            picked = g[:, i] > 0                # only tokens that chose expert i
            if picked.any():
                y[picked] += g[picked, i, None] * expert(x[picked])     # Eq. 1
        return y, g


def importance_loss(g, w=0.1):                  # Eq. 6-7
    imp = g.sum(0)
    return w * (imp.std() / imp.mean()) ** 2


# ---------------------------------------------------------------- tiny LM: attention block + MoE block
D, CTX, E, K = 192, 64, 8, 2


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.attn = nn.MultiheadAttention(D, 4, batch_first=True)
        self.moe = MoE(D, 4 * D, E, K)

    def forward(self, x):
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        a = self.ln1(x)
        x = x + self.attn(a, a, a, attn_mask=mask, need_weights=False)[0]
        B, T, _ = x.shape
        y, g = self.moe(self.ln2(x).reshape(B * T, D))
        return x + y.reshape(B, T, D), g


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, D)
        self.pos = nn.Embedding(CTX, D)
        self.block = Block()
        self.ln = nn.LayerNorm(D)
        self.head = nn.Linear(D, VOCAB)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1), device=idx.device))
        x, g = self.block(x)
        return self.head(self.ln(x)), g


def batch(src, bs=64):
    ix = torch.randint(len(src) - CTX - 1, (bs,))
    x = torch.stack([src[i:i + CTX] for i in ix])
    y = torch.stack([src[i + 1:i + CTX + 1] for i in ix])
    return x.to(dev), y.to(dev)


model = LM().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
STEPS = 3000
t0 = time.time()
for step in range(STEPS + 1):
    model.train()
    x, y = batch(train_ids)
    logits, g = model(x)
    ce = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
    loss = ce + importance_loss(g)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0:
        print(f"step {step:5d}  loss {ce.item():.3f}  {time.time() - t0:.0f}s")

# ---------------------------------------------------------------- where does each word go?
model.eval()
mass = torch.zeros(VOCAB, E)          # summed gate weight per (word, expert)
top1 = torch.zeros(VOCAB, E)          # how often expert is the word's #1 choice
with torch.no_grad():
    for s in range(0, len(val_ids) - CTX, CTX):
        x = val_ids[s:s + CTX][None].to(dev)
        _, g = model(x)
        g = g.cpu()
        w = val_ids[s:s + CTX]
        mass.index_add_(0, w, g)
        top1.index_add_(0, w, F.one_hot(g.argmax(-1), E).float())
count = mass.sum(1)
load = mass.sum(0)
print("expert load (share):", [round(v, 3) for v in (load / load.sum()).tolist()])

MIN = 15
experts = []
for e in range(E):
    share = (mass[:, e] / count.clamp(min=1))          # fraction of this word's routing on expert e
    cand = [(share[i].item(), itos[i], int(count[i])) for i in range(1, VOCAB) if count[i] >= MIN]
    cand.sort(reverse=True)
    experts.append({"expert": e, "load": round((load[e] / load.sum()).item(), 3),
                    "top": [{"word": w, "share": round(s, 3), "n": n} for s, w, n in cand[:20]]})
    print(f"E{e} ({experts[-1]['load']:.0%}):", " ".join(f"{w!r}:{s:.2f}" for s, w, n in cand[:14]))


def route(sentence):
    ws = re.findall(r"[A-Za-z']+|[.,!?;:]|\n", sentence)
    x = torch.tensor([[stoi.get(w, 0) for w in ws]]).to(dev)
    with torch.no_grad():
        _, g = model(x)
    g = g.cpu()
    return [{"word": w, "experts": g[t].nonzero().flatten().tolist(),
             "weights": [round(g[t, i].item(), 2) for i in g[t].nonzero().flatten().tolist()]} for t, w in enumerate(ws)]


examples = {s: route(s) for s in [
    "ROMEO:\nBut, soft! what light through yonder window breaks?",
    "KING RICHARD III:\nNow is the winter of our discontent",
    "First Citizen:\nBefore we proceed any further, hear me speak.",
]}
for s, r in examples.items():
    print(" | ".join(f"{t['word']!r}->{t['experts']}" for t in r))

json.dump({"vocab": VOCAB, "tokens": len(toks), "steps": STEPS, "d": D, "experts_n": E, "k": K,
           "val_loss_ce_last": round(ce.item(), 3), "experts": experts, "examples": examples},
          open(HERE / "lm_results.json", "w"), indent=1)
torch.save(model.state_dict(), HERE / "lm.pt")
print("saved lm_results.json")
