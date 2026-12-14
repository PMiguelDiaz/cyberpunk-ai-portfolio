"""Load M5 training shards (m5/gen.py) and serve padded batches.

All shards are concatenated in memory: floats as float16 to halve the RAM (≈1 KB per decision,
so 5M decisions ≈ 5 GB). Ragged parts (cards, options) are kept flat with per-decision offsets
and padded per batch.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import torch


class Dataset:
    def __init__(self, folders, max_shards: int | None = None, verbose: bool = True):
        files = []
        for f in folders if isinstance(folders, (list, tuple)) else [folders]:
            files += sorted(glob.glob(str(Path(f) / "shard-*.npz")))
        if max_shards:
            files = files[:max_shards]
        if not files:
            raise SystemExit(f"no shard-*.npz files in {folders}")
        parts = {k: [] for k in ("dec_i", "dec_f", "scalars", "tok_i", "tok_f", "opt_i", "opt_f", "opt_visits", "opt_q")}
        shard_of, n_games = [], 0
        for si, f in enumerate(files):
            z = np.load(f)
            for k in parts:
                a = z[k] if k in z else np.full(z["opt_visits"].shape, np.nan, np.float32)  # opt_q: newer shards
                parts[k].append(a.astype(np.float16) if a.dtype == np.float32 and k not in ("dec_f", "opt_visits", "opt_q") else a)
            dec = z["dec_i"].copy()
            dec[:, 0] += n_games  # game ids unique across shards
            parts["dec_i"][-1] = dec
            n_games += z["games"].shape[0]
            shard_of.append(np.full(dec.shape[0], si, dtype=np.int32))
            if verbose and (si + 1) % 500 == 0:
                print(f"  loaded {si + 1}/{len(files)} shards", flush=True)
        self.files = files
        self.n_games = n_games
        for k, v in parts.items():
            setattr(self, k, np.concatenate(v))
        self.shard = np.concatenate(shard_of)
        self.n_tok = self.dec_i[:, 4].astype(np.int64)
        self.n_opt = self.dec_i[:, 5].astype(np.int64)
        self.tok_off = np.concatenate([[0], np.cumsum(self.n_tok)[:-1]])
        self.opt_off = np.concatenate([[0], np.cumsum(self.n_opt)[:-1]])
        if verbose:
            print(f"{len(self)} decisions from {n_games} games in {len(files)} shards", flush=True)

    def __len__(self):
        return self.dec_i.shape[0]

    def split(self, val_frac: float = 0.05, seed: int = 0):
        """Train / validation indices, split by shard (so by game)."""
        rng = np.random.default_rng(seed)
        n = len(self.files)
        val_sh = set(rng.choice(n, max(1, int(n * val_frac)), replace=False).tolist()) if n > 1 else set()
        is_val = np.isin(self.shard, list(val_sh))
        if not is_val.any():  # a single shard: hold out its last decisions instead
            is_val = np.arange(len(self)) >= int(len(self) * (1 - val_frac))
        return np.nonzero(~is_val)[0], np.nonzero(is_val)[0]

    def batch(self, idx: np.ndarray, device="cpu", tau: float = 0.25) -> dict:
        idx = np.asarray(idx)
        B = len(idx)
        nt, no = self.n_tok[idx], self.n_opt[idx]
        T, O = max(1, int(nt.max())), int(no.max())
        ar_t, ar_o = np.arange(T), np.arange(O)
        tm = ar_t[None, :] < nt[:, None]
        om = ar_o[None, :] < no[:, None]
        ti = np.where(tm, self.tok_off[idx][:, None] + ar_t[None, :], 0)
        oi = np.where(om, self.opt_off[idx][:, None] + ar_o[None, :], 0)
        tok_i = self.tok_i[ti] * tm[..., None]
        tok_i[..., 2] = np.where(tm, self.tok_i[ti][..., 2], -1)
        opt_i = self.opt_i[oi] * om[..., None]
        opt_i[..., 1:3] = np.where(om[..., None], self.opt_i[oi][..., 1:3], -1)
        visits = np.where(om, self.opt_visits[oi], 0.0).astype(np.float32)
        if tau != 1.0:
            visits = visits ** (1.0 / tau)
        pi = visits / np.maximum(visits.sum(1, keepdims=True), 1e-9)
        t = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a)).to(device=device, dtype=dt)  # noqa: E731
        return {
            "kind": t(self.dec_i[idx, 2], torch.long),
            "scalars": t(self.scalars[idx], torch.float32),
            "tok_i": t(tok_i, torch.long),
            "tok_f": t(self.tok_f[ti] * tm[..., None], torch.float32),
            "tok_mask": t(tm, torch.bool),
            "opt_i": t(opt_i, torch.long),
            "opt_f": t(self.opt_f[oi] * om[..., None], torch.float32),
            "opt_mask": t(om, torch.bool),
            "pi": t(pi, torch.float32),
            "chosen": t(self.dec_i[idx, 6], torch.long),
            "result": t(self.dec_f[idx, 0], torch.float32),
            "search_value": t(self.dec_f[idx, 1], torch.float32),
        }


def _from_arrays(arrs: dict, device) -> dict:
    ds = Dataset.__new__(Dataset)
    for k, v in arrs.items():
        setattr(ds, k, v)
    ds.n_tok = ds.dec_i[:, 4].astype(np.int64)
    ds.n_opt = ds.dec_i[:, 5].astype(np.int64)
    ds.tok_off = np.concatenate([[0], np.cumsum(ds.n_tok)[:-1]])
    ds.opt_off = np.concatenate([[0], np.cumsum(ds.n_opt)[:-1]])
    return ds.batch(np.arange(len(ds.dec_i)), device=device)


def observation_batch(buf_list: list[dict], device="cpu") -> dict:
    """Env.observe() buffers (one decision each) -> a model batch, for playing with the net."""
    from gen import decode
    arrs = [decode(b) for b in buf_list]
    return _from_arrays({k: np.concatenate([a[k] for a in arrs]) for k in arrs[0]}, device)


def observation_batch_from_buffer(buf: dict, device="cpu") -> dict:
    """cprust.observe_many(envs) buffers -> a model batch."""
    from gen import decode
    return _from_arrays(decode(buf), device)


def info_json(folder) -> dict:
    p = Path(folder) / "info.json"
    return json.loads(p.read_text()) if p.exists() else {}
