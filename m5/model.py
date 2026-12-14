"""M5 network: scores each legal option of a decision (policy) and predicts the win chance (value).

Input is the Rust encoding (see cprust/src/obs.rs and cprust.encoding_info()):
  - cards on the table as a set of tokens (card identity + zone + state, gear linked to its host),
  - game scalars (Gigs, dice, Eddies, turn, attack state, ...) and the decision kind,
  - legal options, each with its type, the cards it points at and a few numbers.

Cards are embedded from their printed features (type, colour, cost, power, RAM, Sell, keywords,
tags, triggers) plus a learned per-card vector, so one network plays any deck.

Architecture: token encoder (transformer over context + cards) -> option scorer (option
embedding + the states of the cards it points at + context, then a layer of self-attention
over the options so they can be compared) -> logits; value head on the context state.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def card_feature_table(db) -> tuple[torch.Tensor, dict]:
    """Row 0 = hidden / no card; row cid+1 = card cid. Returns (table, vocab info)."""
    types = ["legend", "unit", "gear", "program"]
    colors = ["red", "green", "blue", "yellow"]
    kws = sorted({k for c in db.cards for k in c.keywords})
    tags = sorted({t for c in db.cards for t in c.tags})
    trig = sorted({t for c in db.cards for t in c.triggers})
    rows = [[0.0] * (len(types) + len(colors) + 7 + len(kws) + len(tags) + len(trig))]
    for c in db.cards:
        r = [float(c.type == t) for t in types] + [float(c.color == x) for x in colors]
        r += [(c.cost or 0) / 10, (c.power or 0) / 10, (c.ram_cost or 0) / 5, (c.ram_provided or 0) / 5,
              float(bool(c.sell)), float(bool(c.has_spend)), 1.0]
        r += [float(k in c.keywords) for k in kws] + [float(t in c.tags) for t in tags]
        r += [float(t in c.triggers) for t in trig]
        rows.append(r)
    return torch.tensor(rows, dtype=torch.float32), {"keywords": kws, "tags": tags, "triggers": trig,
                                                     "n_cards": len(db.cards)}


class PilotNet(nn.Module):
    def __init__(self, card_table: torch.Tensor, info: dict, d: int = 128, layers: int = 3, heads: int = 4):
        super().__init__()
        self.cfg = {"d": d, "layers": layers, "heads": heads}
        self.register_buffer("card_table", card_table)
        n_cards = card_table.shape[0]
        self.card_feat = nn.Linear(card_table.shape[1], d)
        self.card_id = nn.Embedding(n_cards, d)
        self.zone = nn.Embedding(len(info["zones"]), d)
        self.tok_f = nn.Linear(info["tok_f"], d)
        self.host = nn.Linear(d, d, bias=False)
        self.kind = nn.Embedding(len(info["kinds"]), d)
        self.scal = nn.Sequential(nn.Linear(info["n_scalars"], 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.head = nn.Embedding(len(info["heads"]), d)
        self.opt_f = nn.Linear(info["opt_f"], d)
        self.ref_a = nn.Linear(d, d, bias=False)
        self.ref_b = nn.Linear(d, d, bias=False)
        self.opt_mix = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        oenc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.opt_attn = nn.TransformerEncoder(oenc, 1, enable_nested_tensor=False)
        self.logit = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.value = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def card(self, cid1: torch.Tensor) -> torch.Tensor:
        """cid+1 (0 = hidden) -> embedding."""
        return self.card_feat(self.card_table[cid1]) + self.card_id(cid1)

    def forward(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """b: padded batch (see data.Batcher). Returns (option logits [B, O] with -inf on padding,
        value logit [B])."""
        tok_i, tok_m = b["tok_i"], b["tok_mask"]          # [B,T,3], [B,T]
        B, T, _ = tok_i.shape
        ce = self.card(tok_i[..., 0])
        x = ce + self.zone(tok_i[..., 1]) + self.tok_f(b["tok_f"])
        host = tok_i[..., 2]
        has_host = (host >= 0).unsqueeze(-1)
        host_ce = torch.gather(ce, 1, host.clamp(min=0).unsqueeze(-1).expand(-1, -1, ce.shape[-1]))
        x = x + self.host(host_ce) * has_host
        ctx = self.scal(b["scalars"]) + self.kind(b["kind"])
        seq = torch.cat([ctx.unsqueeze(1), x], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=seq.device), ~tok_m], 1)
        h = self.encoder(seq, src_key_padding_mask=pad)
        hc, ht = h[:, 0], h[:, 1:]

        opt_i, opt_m = b["opt_i"], b["opt_mask"]          # [B,O,4], [B,O]
        o = self.head(opt_i[..., 0]) + self.opt_f(b["opt_f"]) + self.kind(b["kind"]).unsqueeze(1)
        for k, proj in ((1, self.ref_a), (2, self.ref_b)):
            r = opt_i[..., k]
            g = torch.gather(ht, 1, r.clamp(min=0).unsqueeze(-1).expand(-1, -1, ht.shape[-1]))
            o = o + proj(g) * (r >= 0).unsqueeze(-1)
        cid = opt_i[..., 3]
        o = o + self.card(cid) * (cid > 0).unsqueeze(-1)
        o = self.opt_mix(torch.cat([o, hc.unsqueeze(1).expand_as(o)], -1))
        o = self.opt_attn(o, src_key_padding_mask=~opt_m)
        logits = self.logit(o).squeeze(-1).masked_fill(~opt_m, float("-inf"))
        return logits, self.value(hc).squeeze(-1)
