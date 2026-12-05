"""Mini-GPT decoder-only a livello di carattere."""
import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d), nn.Dropout(drop))

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab, ctx, d=128, heads=4, layers=4, drop=0.0):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads, drop) for _ in range(layers))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx, return_hidden=False):
        T = idx.size(1)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=idx.device), 1)
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        hidden = [x]                      # residual stream dopo embedding e ogni blocco
        for blk in self.blocks:
            x = blk(x, mask)
            hidden.append(x)
        logits = self.head(self.ln_f(x))
        return (logits, hidden) if return_hidden else logits

    @torch.no_grad()
    def generate(self, prompts, max_new, stop_id):
        """Greedy decoding. `prompts`: LongTensor (B, T) tutti della stessa lunghezza."""
        x = prompts
        done = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
        for _ in range(max_new):
            if x.size(1) >= self.ctx:
                break
            nxt = self(x)[:, -1].argmax(-1)
            x = torch.cat([x, nxt[:, None]], 1)
            done |= nxt == stop_id
            if done.all():
                break
        return x[:, prompts.size(1):]
