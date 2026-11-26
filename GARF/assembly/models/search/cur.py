"""
annCUR / adaCUR over the trained cross-encoder (arXiv:2305.02996, Alg. 1-2).

Offline, per candidate pool:
    R_anc[q, i] = CE(anchor_query_q, item_i)        # (k_q, |I|) logits
Anchor queries are TRAIN-split fragments (the paper's Q_train); items are the
pool's fragments, tokenized once and held fixed for the episode.

Test time, for ANY query -- a reference fragment or a dynamic partial assembly:
    C_test = CE(query, anchor_items)                # exact, budget-counted
    U      = pinv(R_anc[:, I_anc])                  # (m, k_q)
    e_q    = C_test @ U
    S_hat  = e_q @ R_anc                            # (|I|,)

Only the ITEMS and the ANCHOR QUERIES must be fixed.  The test query is new by
construction -- that is the paper's setting, so dynamic assembly queries are
fully compatible.

adaCUR: budget B split into N_R rounds of k_s = B // N_R.  Round 1 uniform
random or cheap-DE top-k_s; each later round promotes the current top-scoring
items into the anchor set, driving CUR error on the true top-k toward zero.
Final top-k ranked by EXACT CE scores among retrieved anchors (paper 2.2).

Every exact CE forward is counted once (cache).  The budget is real, and the
DE baseline spends the same budget re-ranking, so Recall@B_CE is comparable.
"""
import torch

from .common import stack_tokens


class CURIndex:
    def __init__(self, item_ids, tokens, pooled, R):
        self.item_ids = list(item_ids)
        self.id_to_col = {g: c for c, g in enumerate(self.item_ids)}
        self.tokens = tokens
        self.pooled = pooled
        self.R = R

    def __len__(self):
        return len(self.item_ids)

    @classmethod
    @torch.no_grad()
    def build(cls, ce, anchor_tokens, item_ids, item_tokens, item_pooled,
              device, batch_size=64):
        n = len(item_ids)
        R = torch.zeros(len(anchor_tokens), n, device=device)
        ix, it = stack_tokens(item_tokens, device)
        for r, (axyz, atok) in enumerate(anchor_tokens):
            axyz = axyz.to(device).unsqueeze(0)
            atok = atok.to(device).unsqueeze(0)
            for s in range(0, n, batch_size):
                e = min(s + batch_size, n)
                R[r, s:e] = ce(axyz.expand(e - s, -1, -1), atok.expand(e - s, -1, -1),
                               ix[s:e], it[s:e])
        return cls(item_ids, item_tokens, item_pooled, R)

    def approx(self, c_test, anchor_cols):
        U = torch.linalg.pinv(self.R[:, anchor_cols])
        return (c_test.to(U.dtype) @ U) @ self.R


class BudgetCounter:
    def __init__(self):
        self.calls = 0


class ExactCE:
    """Exact CE scores of one fixed query against pool items, cached + counted."""
    def __init__(self, ce, index, query_tokens, device, counter):
        self.ce, self.index, self.device, self.counter = ce, index, device, counter
        xyz, tok = query_tokens
        self.q_xyz = xyz.to(device).unsqueeze(0)
        self.q_tok = tok.to(device).unsqueeze(0)
        self.cache = {}

    @torch.no_grad()
    def score(self, item_ids, batch_size=64):
        new = [g for g in item_ids if g not in self.cache]
        for s in range(0, len(new), batch_size):
            chunk = new[s:s + batch_size]
            xyz, tok = stack_tokens(
                [self.index.tokens[self.index.id_to_col[g]] for g in chunk], self.device)
            logits = self.ce(self.q_xyz.expand(len(chunk), -1, -1),
                             self.q_tok.expand(len(chunk), -1, -1), xyz, tok)
            for j, g in enumerate(chunk):
                self.cache[g] = float(logits[j])
            self.counter.calls += len(chunk)
        return {g: self.cache[g] for g in item_ids}

    def vec(self, item_ids):
        return torch.tensor([self.cache[g] for g in item_ids], device=self.device)


def _final(index, exact, anchors):
    approx = index.approx(exact.vec(anchors), [index.id_to_col[g] for g in anchors])
    scores = {g: float(approx[c]) for c, g in enumerate(index.item_ids)}
    for g in anchors:
        scores[g] = exact.cache[g]          # exact override on anchors
    return scores


def _sample(scores, k, allowed, sampler, generator):
    allowed = list(allowed)
    k = min(k, len(allowed))
    if k <= 0:
        return []
    if sampler == "topk":
        return sorted(allowed, key=lambda g: scores[g], reverse=True)[:k]
    if sampler == "random":
        perm = torch.randperm(len(allowed), generator=generator).tolist()
        return [allowed[i] for i in perm[:k]]
    probs = torch.softmax(torch.tensor([scores[g] for g in allowed]), 0)
    pick = torch.multinomial(probs, k, replacement=False, generator=generator)
    return [allowed[i] for i in pick.tolist()]


@torch.no_grad()
def adacur_search(index, exact, budget, rounds=5, sampler="topk", init="random",
                  de_logits=None, allowed=None, generator=None, round_log=None):
    allowed = list(index.item_ids) if allowed is None else list(allowed)
    budget = max(1, min(budget, len(allowed)))
    rounds = max(1, min(rounds, budget))
    k_s = max(1, budget // rounds)

    if init == "de" and de_logits is not None:
        first = sorted(allowed, key=lambda g: float(de_logits[index.id_to_col[g]]),
                       reverse=True)[:k_s]
    else:
        perm = torch.randperm(len(allowed), generator=generator).tolist()
        first = [allowed[i] for i in perm[:k_s]]
    exact.score(first)
    anchors = list(first)
    if round_log is not None:
        round_log.append({"round": 1, "new": first, "anchors": list(anchors),
                          "scores": _final(index, exact, anchors),
                          "ce_calls": exact.counter.calls})

    for r in range(2, rounds + 1):
        remaining = [g for g in allowed if g not in anchors]
        if not remaining:
            break
        scores = _final(index, exact, anchors)
        new = _sample(scores, k_s, remaining, sampler, generator)
        exact.score(new)
        anchors += new
        if round_log is not None:
            round_log.append({"round": r, "new": new, "anchors": list(anchors),
                              "scores": _final(index, exact, anchors),
                              "ce_calls": exact.counter.calls})

    scores = _final(index, exact, anchors)
    ranked = sorted(anchors, key=lambda g: exact.cache[g], reverse=True)
    return {"anchors": anchors, "ranked": ranked, "scores": scores}


@torch.no_grad()
def anncur_search(index, exact, budget, anchor_frac=0.5, init="random",
                  de_logits=None, allowed=None, generator=None, round_log=None):
    """One-shot anchors, then spend the rest of the budget re-ranking."""
    allowed = list(index.item_ids) if allowed is None else list(allowed)
    budget = max(1, min(budget, len(allowed)))
    k_i = max(1, min(int(budget * anchor_frac), len(allowed)))
    if init == "de" and de_logits is not None:
        anchors = sorted(allowed, key=lambda g: float(de_logits[index.id_to_col[g]]),
                         reverse=True)[:k_i]
    else:
        perm = torch.randperm(len(allowed), generator=generator).tolist()
        anchors = [allowed[i] for i in perm[:k_i]]
    exact.score(anchors)
    scores = _final(index, exact, anchors)
    if round_log is not None:
        round_log.append({"round": 1, "new": anchors, "anchors": list(anchors),
                          "scores": scores, "ce_calls": exact.counter.calls})
    rest = [g for g in allowed if g not in anchors]
    rerank = sorted(rest, key=lambda g: scores[g], reverse=True)[:budget - len(anchors)]
    if rerank:
        exact.score(rerank)
    scored = anchors + rerank
    return {"anchors": scored,
            "ranked": sorted(scored, key=lambda g: exact.cache[g], reverse=True),
            "scores": _final(index, exact, scored)}


@torch.no_grad()
def brute_search(index, exact, allowed=None):
    allowed = list(index.item_ids) if allowed is None else list(allowed)
    exact.score(allowed)
    return {"anchors": allowed,
            "ranked": sorted(allowed, key=lambda g: exact.cache[g], reverse=True),
            "scores": {g: exact.cache[g] for g in allowed}}


@torch.no_grad()
def de_rank(de, query_pool, index, device):
    q = query_pool.to(device).unsqueeze(0).expand(len(index), -1)
    return de(q, index.pooled.to(device))