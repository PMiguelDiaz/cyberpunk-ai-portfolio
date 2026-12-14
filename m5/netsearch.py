"""M6: search guided by the M5 network.

Same idea as the ISMCTS bot (one tree over moves, a fresh sample of the hidden cards at every
iteration), but the network replaces the random playouts and guides which moves to try:
  - when the search reaches a new position it asks the network instead of playing on at random:
    the value head says how good it is for the player to move, the policy head gives a prior over
    that position's options;
  - moves are picked with PUCT: Q + c * prior * sqrt(N) / (1 + n).
Many searches (one per game) run in lockstep so each network call scores positions from all of
them in one batch on the GPU.
"""
from __future__ import annotations

import math
import os
import random

import numpy as np
import torch

import cprust
from data import observation_batch_from_buffer


class Node:
    __slots__ = ("player", "kids", "v", "n")

    def __init__(self):
        self.player = None     # who decides here
        self.kids = None       # option key -> [visits, value sum (for self.player), prior, Node]
        self.v = 0.5           # network value at expansion (for self.player)
        self.n = 0


def _select(node: Node, keys: list[str], c: float) -> int:
    kids = node.kids
    total = sum(kids[k][0] for k in keys if k in kids)
    sq = math.sqrt(total + 1)
    best, bi = -1e9, 0
    default_p = 1.0 / len(keys)
    for i, k in enumerate(keys):
        st = kids.get(k)
        if st is None:
            st = kids[k] = [0, 0.0, default_p, None]
        n, w, p = st[0], st[1], st[2]
        q = w / n if n else node.v
        s = q + c * p * sq / (1 + n)
        if s > best:
            best, bi = s, i
    return bi


@torch.no_grad()
def _evaluate(net, envs, device):
    """[(priors per option, value for the player to move)] for a list of Envs."""
    b = observation_batch_from_buffer(cprust.observe_many(envs), device)
    logits, v = net(b)
    probs = torch.softmax(logits.float(), -1).cpu().numpy()
    vals = torch.sigmoid(v.float()).cpu().numpy()
    n_opt = b["opt_mask"].sum(-1).cpu().numpy()
    return [(probs[i, :n_opt[i]], float(vals[i])) for i in range(len(envs))]


def use_rust() -> bool:
    """Rust search (cprust.NetSearch) unless $CPAI_SEARCH=python or the installed cprust lacks it."""
    return os.environ.get("CPAI_SEARCH", "rust") != "python" and hasattr(cprust, "NetSearch")


@torch.no_grad()
def _evaluate_raw(net, buf, device):
    """Network outputs for an observe buffer: (probs float32 [n, width], values float32 [n])."""
    b = observation_batch_from_buffer(buf, device)
    logits, v = net(b)
    probs = torch.softmax(logits.float(), -1).cpu().numpy().astype(np.float32)
    vals = torch.sigmoid(v.float()).cpu().numpy().astype(np.float32)
    return np.ascontiguousarray(probs), np.ascontiguousarray(vals)


def search_many_rust(net, roots, sims: int, device, c: float = 1.5, rng: random.Random | None = None,
                     full: bool = False):
    """search_many with the tree walk, determinization and backup in Rust; same results."""
    rng = rng or random.Random(0)
    s = cprust.NetSearch(roots, c)
    for _ in range(sims):
        buf = s.select([rng.getrandbits(64) for _ in roots])
        if buf is not None:
            probs, vals = _evaluate_raw(net, buf, device)
            s.expand(probs.tobytes(), probs.shape[1], vals.tobytes())
    return [tuple(x) for x in s.result(full)]


def search_many(net, roots, sims: int, device, c: float = 1.5, rng: random.Random | None = None, full: bool = False):
    if use_rust():
        return search_many_rust(net, roots, sims, device, c, rng, full)
    return search_many_py(net, roots, sims, device, c, rng, full)


def search_many_py(net, roots, sims: int, device, c: float = 1.5, rng: random.Random | None = None, full: bool = False):
    """Run a search from each root Env (each at a real decision). Returns [(chosen index, visits)],
    or with full=True [(chosen index, visits, mean value per option, root network value)]."""
    rng = rng or random.Random(0)
    trees = [Node() for _ in roots]
    players = [r.player() for r in roots]
    for _ in range(sims):
        leaves = []        # (tree index, env, node, path)
        done = []          # (path, leaf player, value)
        for t, root in enumerate(roots):
            g = root.determinize(players[t], rng.getrandbits(64))
            node, path = trees[t], []
            while True:
                if g.over():
                    w = g.winner()
                    done.append((path, w))
                    break
                if node.kids is None:
                    leaves.append((t, g, node, path))
                    break
                keys = g.options()
                i = _select(node, keys, c)
                st = node.kids[keys[i]]
                path.append((node, st))
                g.step_auto(i)
                if st[3] is None:
                    st[3] = Node()
                node = st[3]
        if leaves:
            ev = _evaluate(net, [x[1] for x in leaves], device)
            for (t, g, node, path), (pri, v) in zip(leaves, ev):
                keys = g.options()
                node.player = g.player()
                node.v = v
                node.kids = {k: [0, 0.0, float(p), None] for k, p in zip(keys, pri)}
                for parent, st in path:
                    st[0] += 1
                    st[1] += v if parent.player == node.player else 1.0 - v
        for path, w in done:
            for parent, st in path:
                st[0] += 1
                st[1] += 0.5 if w == -1 else float(w == parent.player)
    out = []
    for root, tree in zip(roots, trees):
        keys = root.options()
        visits = [tree.kids[k][0] if tree.kids and k in tree.kids else 0 for k in keys]
        prior = [tree.kids[k][2] if tree.kids and k in tree.kids else 0.0 for k in keys]
        best = max(range(len(keys)), key=lambda i: (visits[i], prior[i]))
        if full:
            q = [tree.kids[k][1] / tree.kids[k][0] if tree.kids and k in tree.kids and tree.kids[k][0] else 0.0
                 for k in keys]
            out.append((best, visits, q, tree.v))
        else:
            out.append((best, visits))
    return out
