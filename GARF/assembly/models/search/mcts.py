"""
Monte Carlo Tree Search with a LEARNED stopping action and batch expansion.

  selection        PUCT: Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
  priors           adaCUR retrieves a BATCH of candidates under a per-node
                   budget of exact cross-encoder calls; one softmax over
                   [match logits ..., stop logit] gives P(s,.)
  expansion        up to `expansion_width` children per visit (many-candidate
                   expansion), each a separate simulation for visit accounting
  evaluation       STOP  -> stop probability (assembly completeness)
                   place -> pose-conditioned critic at the final pose
  backpropagation  N += 1, W += v along the visited path, per child

STOP is action id -1 (real fragment ids are >= 0).  A STOP child is terminal
and costs no geometry, no re-encode and no flow matching.  `max_depth` is a
safety budget only; -1 resolves to the whole pool.  Termination is normally
decided by the stop head winning the prior/visit competition.
"""
import math
import torch

from .common import apply_pose, cloud_tokens
from .cur import ExactCE, adacur_search, de_rank
from .fm_refine import build_pair_batch, fm_plateau_refine

STOP = -1


class MCTSNode:
    __slots__ = ("parent", "action", "prior", "children", "N", "W",
                 "placed", "poses", "pts", "nrm", "xyz", "tok", "pooled",
                 "value", "priors", "actions", "exact", "cls_cache",
                 "is_stop", "stop_prob")

    def __init__(self, parent, action, prior, placed, poses, pts, nrm,
                 xyz, tok, pooled, value, is_stop=False):
        self.parent, self.action, self.prior = parent, action, prior
        self.children = {}
        self.N, self.W = 0, 0.0
        self.placed, self.poses = placed, poses
        self.pts, self.nrm = pts, nrm
        self.xyz, self.tok, self.pooled = xyz, tok, pooled
        self.value = value
        self.priors, self.actions, self.exact = None, None, None
        self.cls_cache = {}
        self.is_stop = is_stop
        self.stop_prob = 0.0

    @property
    def Q(self):
        return self.W / self.N if self.N else 0.0


class MCTSPlanner:
    def __init__(self, scorer, ce, de, index, frac_seg, counter, garf=None,
                 num_simulations=64, c_puct=1.5, max_depth=-1,
                 expansion_width=4, num_candidates=-1,
                 ce_budget=8, cur_rounds=4, cur_sampler="topk", cur_init="de",
                 num_tokens=128, refine_mode="none",
                 fm_iters=4, fm_steps=20, fm_patience=2, fm_min_delta=0.005,
                 fm_noise=0.0, rollout_depth=0, seed=0):
        self.scorer, self.ce, self.de = scorer, ce, de
        self.index, self.fe, self.counter = index, frac_seg, counter
        self.garf = garf
        self.num_simulations, self.c_puct, self.max_depth = num_simulations, c_puct, max_depth
        self.expansion_width = max(1, expansion_width)
        self.num_candidates = num_candidates
        self.ce_budget, self.cur_rounds = ce_budget, cur_rounds
        self.cur_sampler, self.cur_init = cur_sampler, cur_init
        self.K = num_tokens
        self.refine_mode = refine_mode
        self.fm_iters, self.fm_steps = fm_iters, fm_steps
        self.fm_patience, self.fm_min_delta, self.fm_noise = fm_patience, fm_min_delta, fm_noise
        self.rollout_depth, self.seed = rollout_depth, seed
        self.expand_log = []
        self.fm_calls = 0

    # ---------------------------------------------------------------- priors
    @torch.no_grad()
    def _ensure_priors(self, node, parts, allowed):
        if node.priors is not None:
            return
        if node.is_stop:
            node.priors, node.actions = {}, []
            return
        dev = node.tok.device
        ax = node.xyz.unsqueeze(0)
        at = node.tok.unsqueeze(0)
        node.stop_prob = float(self.scorer.stop_prob(ax, at)[0])
        stop_l = self.scorer.stop_logit(ax, at)[0]

        remaining = [g for g in allowed if g not in node.placed]
        if not remaining or len(node.placed) >= self.max_depth:
            node.priors, node.actions = {STOP: 1.0}, [STOP]
            return

        if node.exact is None:
            node.exact = ExactCE(self.ce, self.index, (node.xyz, node.tok),
                                 dev, self.counter)
        de_logits = de_rank(self.de, node.pooled, self.index, dev)
        gen = torch.Generator().manual_seed(
            self.seed + 7919 * len(node.placed) + hash(tuple(node.placed)) % 99991)
        res = adacur_search(self.index, node.exact, self.ce_budget,
                            self.cur_rounds, self.cur_sampler, self.cur_init,
                            de_logits, allowed=remaining, generator=gen)
        cands = res["ranked"] if self.num_candidates < 0 \
            else res["ranked"][:self.num_candidates]
        if not cands:
            node.priors, node.actions = {STOP: 1.0}, [STOP]
            return

        xyz = torch.stack([parts[g]["tokens"][0] for g in cands]).to(dev)
        tok = torch.stack([parts[g]["tokens"][1] for g in cands]).to(dev)
        n = len(cands)
        cls = self.scorer.encode(ax.expand(n, -1, -1), at.expand(n, -1, -1), xyz, tok)
        node.cls_cache = {g: cls[i].detach() for i, g in enumerate(cands)}
        probs = torch.softmax(torch.cat([self.scorer.logit(cls), stop_l.reshape(1)]), 0)
        node.priors = {g: float(probs[i]) for i, g in enumerate(cands)}
        node.priors[STOP] = float(probs[-1])
        node.actions = sorted(node.priors, key=lambda a: node.priors[a], reverse=True)

    # ---------------------------------------------------------------- expand
    @torch.no_grad()
    def _expand(self, node, action, parts, sim):
        dev = node.tok.device
        if action == STOP:
            child = MCTSNode(node, STOP, node.priors[STOP], node.placed,
                             dict(node.poses), node.pts, node.nrm,
                             node.xyz, node.tok, node.pooled,
                             value=node.stop_prob, is_stop=True)
            node.children[STOP] = child
            self.expand_log.append({
                "sim": sim, "path": list(node.placed), "action": STOP,
                "prior": node.priors[STOP], "pose": [0.0] * 7,
                "value": node.stop_prob, "critic": node.stop_prob,
                "is_stop": True, "fm_iters": 0, "critic_history": [],
                "fm_calls": self.fm_calls, "ce_calls": self.counter.calls})
            return child

        p = parts[action]
        cls = node.cls_cache[action]
        first = self.scorer.pose(cls.unsqueeze(0))[0]
        pose, score, iters, hist = first, None, 0, []
        if self.refine_mode == "fm_plateau":
            if self.garf is None:
                raise RuntimeError("refine_mode=fm_plateau requires the GARF model")
            pair = build_pair_batch(node.pts, node.nrm, p["pts"], p["nrm"], p["scale"])
            pose, score, iters, hist = fm_plateau_refine(
                self.garf, self.scorer, cls.unsqueeze(0), pair, first,
                self.fm_iters, self.fm_steps, self.fm_patience,
                self.fm_min_delta, self.fm_noise)
            self.fm_calls += iters
        if score is None:
            score = float(self.scorer.critic(cls.unsqueeze(0), pose.unsqueeze(0))[0])

        w, wn = apply_pose(p["pts"], p["nrm"], pose[:3], pose[3:], p["scale"])
        pts = torch.cat([node.pts, w], 0)
        nrm = torch.cat([node.nrm, wn], 0)
        xyz, tok, pooled = cloud_tokens(
            self.fe, pts, nrm, self.K, self.seed + 31 * len(node.placed) + action)
        value = score
        if self.rollout_depth > 0:
            value = 0.5 * score + 0.5 * self._rollout(node, action, parts)

        child = MCTSNode(node, action, node.priors[action],
                         node.placed + (action,),
                         {**node.poses, action: pose.detach().cpu().numpy()},
                         pts, nrm, xyz, tok, pooled, value)
        node.children[action] = child
        self.expand_log.append({
            "sim": sim, "path": list(node.placed), "action": action,
            "prior": node.priors[action], "pose": pose.detach().cpu().tolist(),
            "value": value, "critic": score, "is_stop": False,
            "fm_iters": iters, "critic_history": hist,
            "fm_calls": self.fm_calls, "ce_calls": self.counter.calls})
        return child

    @torch.no_grad()
    def _rollout(self, node, action, parts):
        """Cheap completion estimate from match logits; no FM, no re-encoding."""
        placed = set(node.placed) | {action}
        rem = [g for g in parts if g not in placed]
        if not rem:
            return 0.0
        dev = node.tok.device
        xyz = torch.stack([parts[g]["tokens"][0] for g in rem]).to(dev)
        tok = torch.stack([parts[g]["tokens"][1] for g in rem]).to(dev)
        n = len(rem)
        cls = self.scorer.encode(node.xyz.unsqueeze(0).expand(n, -1, -1),
                                 node.tok.unsqueeze(0).expand(n, -1, -1), xyz, tok)
        probs = torch.sigmoid(self.scorer.logit(cls))
        order = torch.argsort(probs, descending=True).tolist()
        vals = [float(probs[i]) for i in order[:self.rollout_depth]]
        return sum(vals) / len(vals) if vals else 0.0

    def _select(self, node):
        sqrtN = math.sqrt(max(1, node.N))
        best, best_s = None, -float("inf")
        for a, ch in node.children.items():
            s = ch.Q + self.c_puct * ch.prior * sqrtN / (1 + ch.N)
            if s > best_s:
                best, best_s = ch, s
        return best

    # ---------------------------------------------------------------- run
    @torch.no_grad()
    def run(self, ref_id, parts):
        if self.max_depth < 0:
            self.max_depth = len(parts)
        r = parts[ref_id]
        pose = r["pose"]
        # Establish the world frame: the reference is placed at its GT pose.
        pts, nrm = apply_pose(r["pts"], r["nrm"], pose[:3], pose[3:], r["scale"])
        xyz, tok, pooled = cloud_tokens(self.fe, pts, nrm, self.K, self.seed)
        root = MCTSNode(None, None, 1.0, (ref_id,), {ref_id: None},
                        pts, nrm, xyz, tok, pooled, value=0.0)
        allowed = [g for g in parts if g != ref_id]

        sims = 0
        while sims < self.num_simulations:
            node, path = root, [root]
            while True:
                self._ensure_priors(node, parts, allowed)
                if node.is_stop or not node.actions:
                    break
                if any(a not in node.children for a in node.actions):
                    break
                node = self._select(node)
                path.append(node)

            if node.is_stop or not node.actions:
                for n in path:
                    n.N += 1
                    n.W += node.value
                sims += 1
                continue

            unexp = [a for a in node.actions if a not in node.children]
            for a in unexp[:self.expansion_width]:
                child = self._expand(node, a, parts, sims)
                for n in path + [child]:
                    n.N += 1
                    n.W += child.value
                sims += 1
                if sims >= self.num_simulations:
                    break

        placed, poses, chosen = [ref_id], {}, [ref_id]
        node, stopped = root, False
        while node.children:
            node = max(node.children.values(), key=lambda c: (c.N, c.Q))
            if node.is_stop:
                stopped = True
                break
            placed.append(node.action)
            poses.update(node.poses)
            chosen.append(node.action)

        nodes, stack = [], [root]
        while stack:
            n = stack.pop()
            if n.parent is not None:
                # STOP leaves `placed` unchanged; append the action so the node
                # id stays unique instead of colliding with its parent.
                nid = list(n.placed) + [STOP] if n.is_stop else list(n.placed)
                nodes.append({"path": nid, "action": n.action,
                              "N": n.N, "Q": n.Q, "prior": n.prior,
                              "is_stop": n.is_stop})
            stack.extend(n.children.values())
        return {"placed": placed, "poses": poses, "chosen": chosen, "nodes": nodes,
                "expand_log": self.expand_log, "fm_calls": self.fm_calls,
                "ce_calls": self.counter.calls, "sims": sims,
                "stopped_early": stopped, "stop_prob": node.stop_prob,
                "n_placed": len(placed)}