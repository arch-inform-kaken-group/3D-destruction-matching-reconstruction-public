"""
Train ONE of THREE search models on real per-step Jomon batches.

  ++search_type=ce        one-shot cross-encoder (+ dual-encoder for adaCUR init)
  ++search_type=mcts_fp   MCTS + first pose + learned STOP
  ++search_type=mcts_fmp  MCTS + first pose + flow-matching plateau + learned STOP

Splits: JomonDataModule.val_dataloader serves the held-out pots with
deterministic test seeds (test_base_seed + index).  Train fractures are reseeded
per __getitem__, so every step sees new geometry.  The cross-object memory bank
is TRAIN-only; validation never touches it and never corrupts assemblies.

Labels from batch["graph"] (real destruct adjacency):
  positive       remaining fragment adjacent to the partial assembly
  hard negative  same pot, not adjacent
  cross negative different pot (batch, or train-only bank)

Assemblies are merged in WORLD frame with the scale applied before rotation
(the GARF pose convention) and re-encoded through the frozen PTv3 encoder.

ROBUSTNESS: 20% of training assemblies get 1 to 3 real foreign fragments 
injected at random poses BEFORE the next candidate is evaluated. This 
explicitly teaches the scorer to handle states where the search has already 
selected multiple wrong pieces, matching real evaluation failure modes.

mcts_fmp additionally runs the FROZEN GARF flow matcher on sampled pairs and
supervises the critic at the FM-refined pose, plus a consistency term pulling
the first pose toward the FM output. FM runs under no_grad.

Validation traces:
  Every validation epoch saves JSON + PNG to
  output/search_checkpoints/{search_type}/validation/
  CE arm: top-K retrieval based on CE scores
  MCTS arms: greedy adjacency-based selection (lightweight, no full MCTS)
"""
import random
import json
from collections import OrderedDict
from pathlib import Path

import hydra
import torch
import torch.nn.functional as F
import lightning as L
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import pytorch3d.transforms as p3dt
import trimesh
from omegaconf import DictConfig, OmegaConf
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping

from assembly.models.search.common import (
    apply_pose, part_slice, part_feats, merge_world, normalize_quat,
    extract_point_feats, encode_clouds, sample_tokens, pose_losses)
from assembly.models.search.cross_encoder import FragmentCrossEncoder, DualEncoder
from assembly.models.search.tree_scorer import TreeSearchScorer
from assembly.models.search.fm_refine import build_pair_batch, fm_solve

if not OmegaConf.has_resolver("getIndex"):
    OmegaConf.register_new_resolver("getIndex", lambda lst, idx: lst[idx])

SEARCH_TYPES = ("ce", "mcts_fp", "mcts_fmp")


class FragmentBank:
    """TRAIN-only FIFO of fragment records for cross-object negatives."""
    def __init__(self, max_objects=48):
        self.max_objects = max_objects
        self._store = OrderedDict()
        self._n = 0

    def push(self, obj, parts):
        self._store[(self._n, obj)] = {"obj": obj, "parts": [
            {k: (v.detach().cpu() if torch.is_tensor(v) else
                 ((v[0].detach().cpu(), v[1].detach().cpu()) if k == "tokens" else v))
             for k, v in p.items()} for p in parts]}
        self._n += 1
        while len(self._store) > self.max_objects:
            self._store.popitem(last=False)

    def sample(self, exclude, device):
        pool = [v for v in self._store.values() if v["obj"] != exclude]
        if not pool:
            return None
        p = random.choice(random.choice(pool)["parts"])
        return {"pooled": p["pooled"].to(device),
                "tokens": (p["tokens"][0].to(device), p["tokens"][1].to(device))}

    def __len__(self):
        return len(self._store)


class SearchModule(L.LightningModule):
    def __init__(self, feature_extractor, garf_model=None, search_type="ce",
                 lr=1e-4, num_tokens=128, d_model=128, n_layers=2, n_heads=4,
                 dropout=0.1, max_expansions=4, pairs_per_object=8,
                 bank_max_objects=48, corrupt_prob=0.2, distill_weight=0.5,
                 fm_pairs_per_step=2, fm_train_steps=10, fm_weight=1.0,
                 consistency_weight=0.3, stop_weight=1.0, complete_prob=0.25,
                 near_complete_prob=0.25, query_per_object=4,
                 val_trace_dir=None, val_trace_samples=2, val_trace_top_k=0,
                 val_trace_every_n_epochs=5, min_expand_prob=0.35,
                 early_beam_width=4, early_beam_depth=2):
        super().__init__()
        self.save_hyperparameters(ignore=["feature_extractor", "garf_model"])
        if search_type not in SEARCH_TYPES:
            raise ValueError(f"search_type must be one of {SEARCH_TYPES}")
        self.search_type = search_type
        self.fe = feature_extractor
        self.garf = garf_model
        
        for p in self.fe.parameters():
            p.requires_grad = False
        self.fe.eval()
        if self.garf is not None:
            self.garf.eval()
            for p in self.garf.parameters():
                p.requires_grad = False
                
        self.lr, self.K = lr, num_tokens
        self.max_expansions = max_expansions
        self.pairs_per_object = pairs_per_object
        self.corrupt_prob = corrupt_prob
        self.distill_weight = distill_weight
        self.fm_pairs_per_step = fm_pairs_per_step
        self.fm_train_steps = fm_train_steps
        self.fm_weight = fm_weight
        self.consistency_weight = consistency_weight
        self.stop_weight = stop_weight
        self.complete_prob = complete_prob
        self.near_complete_prob = near_complete_prob
        self.query_per_object = int(query_per_object)
        self.val_trace_dir = val_trace_dir
        self.val_trace_samples = int(val_trace_samples)
        self.val_trace_top_k = int(val_trace_top_k)
        self.val_trace_every_n_epochs = max(1, int(val_trace_every_n_epochs))
        self.min_expand_prob = float(min_expand_prob)
        self.early_beam_width = int(early_beam_width)
        self.early_beam_depth = int(early_beam_depth)
        if val_trace_dir:
            Path(val_trace_dir).mkdir(parents=True, exist_ok=True)

        C = feature_extractor.pc_feat_dim
        kw = dict(feat_dim=C, d_model=d_model, n_layers=n_layers,
                  n_heads=n_heads, dropout=dropout, num_tokens=num_tokens)
        self.de = DualEncoder(feat_dim=C)
        if search_type == "ce":
            self.ce = FragmentCrossEncoder(**kw)
        else:
            self.scorer = TreeSearchScorer(**kw)
            if search_type == "mcts_fmp" and garf_model is None:
                raise ValueError("search_type=mcts_fmp requires the GARF model "
                                 "for flow-matching plateau supervision")
        self.bank = FragmentBank(bank_max_objects)

    # ---------------------------------------------------------------- data
    def _gather(self, batch):
        feats = extract_point_feats(self.fe, batch)
        ppp = batch["points_per_part"]
        gt = torch.cat([batch["translations"], batch["quaternions"]], dim=-1)
        objects = []
        for b in range(ppp.shape[0]):
            valid = torch.where(ppp[b] > 0)[0]
            if valid.numel() < 2:
                continue
            parts = []
            for idx in valid.tolist():
                pts, nrm, s = part_slice(batch, b, idx)
                pf = part_feats(feats, ppp, b, idx)
                xyz, tok = sample_tokens(pts, pf, self.K)
                parts.append({"idx": idx, "pts": pts, "nrm": nrm, "scale": s,
                              "pose": gt[b, idx], "pooled": pf.mean(0),
                              "tokens": (xyz, tok)})
            adj = batch["graph"][b].index_select(0, valid).index_select(1, valid).bool()
            objects.append({"obj": int(batch["index"][b]), "parts": parts, "adj": adj})
        return objects

    def _samples(self, objects, stage):
        """
        Assembly states with real adjacency labels AND a completeness label.
        """
        out = []
        corrupt_ok = stage == "train"
        for obj in objects:
            parts, adj, V = obj["parts"], obj["adj"], len(obj["parts"])
            others = [o for o in objects if o["obj"] != obj["obj"]]
            starts = random.sample(range(V), min(self.query_per_object, V))
            for s0 in starts:
                r = random.random()
                if r < self.complete_prob:
                    sel, stop_gt, pos = list(range(V)), 1.0, None
                    detach = []
                elif r < self.complete_prob + self.near_complete_prob:
                    miss = random.randrange(V)
                    sel = [i for i in range(V) if i != miss]
                    stop_gt, pos, detach = 0.0, miss, []
                else:
                    sel = [s0]
                    depth = random.randint(1, min(self.max_expansions, V - 1))
                    for _ in range(depth - 1):
                        rem = [i for i in range(V) if i not in sel]
                        touch = adj[sel].any(dim=0)
                        att = [i for i in rem if bool(touch[i])]
                        if not att:
                            break
                        sel.append(random.choice(att))
                    rem = [i for i in range(V) if i not in sel]
                    touch = adj[sel].any(dim=0)
                    att = [i for i in rem if bool(touch[i])]
                    detach = [i for i in rem if not bool(touch[i])]
                    pos = random.choice(att) if att else None
                    stop_gt = 0.0

                pts, nrm = merge_world(parts, sel)
                corrupted = False
                
                # ROBUSTNESS: Inject 1 to 3 foreign pieces to simulate search getting off-track
                if corrupt_ok and others and random.random() < self.corrupt_prob:
                    num_corrupt = random.randint(1, 3)
                    for _ in range(num_corrupt):
                        op = random.choice(random.choice(others)["parts"])
                        t = torch.randn(3, device=pts.device) * 0.5
                        qq = torch.randn(4, device=pts.device)
                        qq = qq / (qq.norm() + 1e-8)
                        w, wn = apply_pose(op["pts"], op["nrm"], t, qq, op["scale"])
                        pts = torch.cat([pts, w], 0)
                        nrm = torch.cat([nrm, wn], 0)
                    corrupted = True
                    stop_gt = 0.0  # a complete-but-contaminated pot is not done

                cross = None
                if others:
                    cross = random.choice(random.choice(others)["parts"])
                elif stage == "train":
                    cross = self.bank.sample(obj["obj"], self.device)
                out.append({"pts": pts, "nrm": nrm, "parts": parts,
                            "pos": pos, "detach": detach, "cross": cross,
                            "stop_gt": stop_gt, "corrupted": corrupted,
                            "canonical": False, "query_tokens": None})
        return out

    def _gather_all_negatives(self, s, objects, obj_idx, max_negs=24):
        """Collect all hard (same-pot non-adjacent) and cross-pot negatives for ranking."""
        parts = s["parts"]
        negs = [parts[d] for d in s["detach"]]
        for oi, o in enumerate(objects):
            if oi != obj_idx:
                negs.extend(o["parts"])
        if len(negs) > max_negs:
            negs = random.sample(negs, max_negs)
        # Also pull from FIFO bank for extra cross-pot diversity
        for _ in range(4):
            b_item = self.bank.sample(objects[obj_idx]["obj"], self.device)
            if b_item is not None:
                negs.append(b_item)
        return negs

    # ---------------------------------------------------------------- CE
    def _ce_loss(self, objects, stage):
        samples = self._samples(objects, stage)
        if not samples:
            return None
        feats = encode_clouds(self.fe, [s["pts"] for s in samples],
                              [s["nrm"] for s in samples])
        qx, qt, ix, it, ys = [], [], [], [], []
        dq, di = [], []
        rank_groups = []

        # Map each sample back to its true obj_id so bank.sample() NEVER pulls same-pot fragments
        sample_obj_ids = []
        for obj in objects:
            V = len(obj["parts"])
            sample_obj_ids.extend([obj["obj"]] * min(self.query_per_object, V))

        for si, (s, af) in enumerate(zip(samples, feats)):
            if s["pos"] is None:
                continue
            obj_id = sample_obj_ids[si] if si < len(sample_obj_ids) else -1
            axyz, atok = sample_tokens(s["pts"], af, self.K)
            apool = F.normalize(af.mean(0), dim=-1)
            parts = s["parts"]

            negs = [parts[d] for d in s["detach"]]
            if s["cross"] is not None:
                negs.append(s["cross"])
            for _ in range(4):
                b_item = self.bank.sample(obj_id, self.device)
                if b_item is not None:
                    negs.append(b_item)

            start = len(ys)
            pos_p = parts[s["pos"]]
            qx.append(axyz); qt.append(atok)
            ix.append(pos_p["tokens"][0]); it.append(pos_p["tokens"][1])
            ys.append(1.0)
            dq.append(apool); di.append(F.normalize(pos_p["pooled"], dim=-1))

            for np_item in negs:
                qx.append(axyz); qt.append(atok)
                ix.append(np_item["tokens"][0]); it.append(np_item["tokens"][1])
                ys.append(0.0)
                dq.append(apool); di.append(F.normalize(np_item["pooled"], dim=-1))
            rank_groups.append((start, len(ys)))

        if not ys:
            return None

        logit = self.ce(torch.stack(qx), torch.stack(qt),
                        torch.stack(ix), torch.stack(it))
        y = torch.tensor(ys, device=self.device)

        # Gentle positive weight (capped at 2.0) prevents gradient explosion & logit collapse
        n_pos = float(len(rank_groups))
        n_neg = float(len(ys) - len(rank_groups))
        pos_w = torch.tensor(min(2.0, max(1.0, n_neg / max(n_pos, 1.0))), device=self.device)
        bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_w)

        # Normalized inputs keep DualEncoder logits in a healthy [-15, 15] range
        de_logit = self.de(torch.stack(dq), torch.stack(di))
        de_bce = F.binary_cross_entropy_with_logits(de_logit, y, pos_weight=pos_w)

        ce_rank = torch.stack([
            F.cross_entropy(logit[st:ed].unsqueeze(0), torch.zeros(1, dtype=torch.long, device=self.device))
            for st, ed in rank_groups if ed - st > 1
        ]).mean() if any(ed - st > 1 for st, ed in rank_groups) else torch.tensor(0.0, device=self.device)

        de_rank = torch.stack([
            F.cross_entropy(de_logit[st:ed].unsqueeze(0), torch.zeros(1, dtype=torch.long, device=self.device))
            for st, ed in rank_groups if ed - st > 1
        ]).mean() if any(ed - st > 1 for st, ed in rank_groups) else torch.tensor(0.0, device=self.device)

        distill = F.smooth_l1_loss(de_logit, logit.detach())
        loss = bce + de_bce + 0.5 * (ce_rank + de_rank) + self.distill_weight * distill

        B = len(objects)
        with torch.no_grad():
            acc = ((logit > 0).float() == y).float().mean()
            dacc = ((de_logit > 0).float() == y).float().mean()
            top1 = torch.tensor(float(sum(
                int(logit[st:ed].argmax().item() == 0) for st, ed in rank_groups
            )) / max(len(rank_groups), 1), device=self.device)
        for k, v in (("ce_bce", bce), ("ce_rank", ce_rank), ("ce_top1", top1),
                     ("ce_acc", acc), ("de_bce", de_bce), ("de_distill", distill),
                     ("de_acc", dacc)):
            self.log(f"{stage}/{k}", v, batch_size=B)
        return loss

    # ---------------------------------------------------------------- MCTS heads
    @torch.no_grad()
    def _mine_hard_bank_negatives(self, apool_norm, exclude_obj_id, k=4, pool_size=32):
        """
        Simulate adaCUR/DualEncoder retrieval during training by scoring a candidate
        pool from FragmentBank with `self.de` and returning the top-k hardest
        cross-pot lookalikes.
        """
        candidates = []
        for _ in range(pool_size):
            item = self.bank.sample(exclude_obj_id, self.device)
            if item is not None:
                candidates.append(item)
        if not candidates:
            return []
        cand_pools = F.normalize(torch.stack([c["pooled"] for c in candidates]), dim=-1)
        q_pools = apool_norm.unsqueeze(0).expand_as(cand_pools)
        scores = self.de(q_pools, cand_pools)
        top_idx = torch.topk(scores, k=min(k, len(candidates))).indices.tolist()
        return [candidates[i] for i in top_idx]

    def _tree_loss(self, objects, stage):
        samples = self._samples(objects, stage)
        if not samples:
            return None
        feats = encode_clouds(self.fe, [s["pts"] for s in samples],
                              [s["nrm"] for s in samples])
        qx, qt, ix, it, ys, is_pos, gts, meta = [], [], [], [], [], [], [], []
        a_xyz, a_tok, stop_y = [], [], []
        rank_groups = []

        sample_obj_ids = []
        for obj in objects:
            V = len(obj["parts"])
            sample_obj_ids.extend([obj["obj"]] * min(self.query_per_object, V))

        for si, (s, af) in enumerate(zip(samples, feats)):
            obj_id = sample_obj_ids[si] if si < len(sample_obj_ids) else -1
            axyz, atok = sample_tokens(s["pts"], af, self.K)
            a_xyz.append(axyz); a_tok.append(atok); stop_y.append(s["stop_gt"])
            s["asm_xyz"], s["asm_tok"] = axyz, atok
            parts = s["parts"]
            entries = []
            if s["pos"] is not None:
                entries.append((parts[s["pos"]], 1.0, True))
            for d_idx in s["detach"]:
                entries.append((parts[d_idx], 0.0, False))
            if s["cross"] is not None:
                entries.append((s["cross"], 0.0, False))
            apool_norm = F.normalize(af.mean(0), dim=-1)
            hard_negs = self._mine_hard_bank_negatives(apool_norm, obj_id, k=4, pool_size=32)
            for b_item in hard_negs:
                entries.append((b_item, 0.0, False))

            start = len(ys)
            for p, y_val, pos in entries:
                qx.append(axyz); qt.append(atok)
                ix.append(p["tokens"][0]); it.append(p["tokens"][1])
                ys.append(y_val); is_pos.append(pos)
                gts.append(p["pose"] if pos else torch.zeros(7, device=self.device))
                meta.append({"si": si, "asm_pts": s["pts"], "asm_nrm": s["nrm"],
                             "part": p, "is_pos": pos})
            if s["pos"] is not None and len(ys) - start > 1:
                rank_groups.append((start, len(ys)))

        B = len(objects)
        stop_logit = self.scorer.stop_logit(torch.stack(a_xyz), torch.stack(a_tok))
        stop_t = torch.tensor(stop_y, device=self.device)
        stop_bce = F.binary_cross_entropy_with_logits(stop_logit, stop_t)
        loss = self.stop_weight * stop_bce
        with torch.no_grad():
            stop_acc = ((stop_logit > 0).float() == stop_t).float().mean()
            n_complete = stop_t.sum()
        logs = {"stop_bce": stop_bce, "stop_acc": stop_acc,
                "complete_states": n_complete}

        if not ys:
            for k, v in logs.items():
                self.log(f"{stage}/{k}", v, batch_size=B)
            return loss

        logit, pose, cls = self.scorer(torch.stack(qx), torch.stack(qt),
                                       torch.stack(ix), torch.stack(it))
        y = torch.tensor(ys, device=self.device)
        pmask = torch.tensor(is_pos, device=self.device)
        gt = torch.stack(gts)

        n_pos = max(float(pmask.sum().item()), 1.0)
        n_neg = max(float((~pmask).sum().item()), 1.0)
        pos_w = torch.tensor(min(2.0, max(1.0, n_neg / n_pos)), device=self.device)

        # Distill TreeSearchScorer adjacency into DualEncoder so adaCUR aligns with MCTS
        dq = torch.stack([F.normalize(feats[m["si"]].mean(0), dim=-1) for m in meta])
        di = torch.stack([F.normalize(m["part"]["pooled"], dim=-1) for m in meta])
        de_logit = self.de(dq, di)
        de_bce = F.binary_cross_entropy_with_logits(de_logit, y, pos_weight=pos_w)
        de_distill = F.smooth_l1_loss(de_logit, logit.detach())
        loss = loss + 0.5 * de_bce + self.distill_weight * de_distill

        adj_bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_w)
        rank_loss = torch.stack([
            F.cross_entropy(logit[st:ed].unsqueeze(0), torch.zeros(1, dtype=torch.long, device=self.device))
            for st, ed in rank_groups
        ]).mean() if rank_groups else torch.tensor(0.0, device=self.device)

        crit_bce = F.binary_cross_entropy(self.scorer.critic(cls, pose), y)
        t_l, q_l = pose_losses(pose[pmask], gt[pmask])
        loss = loss + adj_bce + 0.5 * rank_loss + crit_bce + t_l + q_l

        with torch.no_grad():
            top1 = torch.tensor(float(sum(
                int(logit[st:ed].argmax().item() == 0) for st, ed in rank_groups
            )) / max(len(rank_groups), 1), device=self.device)
        logs.update({"adj_bce": adj_bce, "adj_rank": rank_loss, "adj_top1": top1,
                     "critic_bce": crit_bce, "trans": t_l, "quat": q_l})

        if self.search_type == "mcts_fmp":
            pos_idxs = [i for i, m in enumerate(meta) if m["is_pos"] and "pts" in m["part"]]
            neg_idxs = [i for i, m in enumerate(meta) if not m["is_pos"] and "pts" in m["part"]]
            random.shuffle(pos_idxs); random.shuffle(neg_idxs)
            k_pos = max(1, self.fm_pairs_per_step // 2)
            idxs = pos_idxs[:k_pos] + neg_idxs[:max(1, self.fm_pairs_per_step - k_pos)]

            fm_crit, fm_cons, dt, dq = [], [], [], []
            for i in idxs:
                m = meta[i]
                p = m["part"]
                pair = build_pair_batch(m["asm_pts"], m["asm_nrm"],
                                        p["pts"], p["nrm"], p["scale"])
                with torch.no_grad():
                    refined = fm_solve(self.garf, pair, pose[i].detach(),
                                       num_steps=self.fm_train_steps)
                fm_crit.append(F.binary_cross_entropy(
                    self.scorer.critic(cls[i].unsqueeze(0), refined.unsqueeze(0)),
                    y[i].reshape(1)))
                if m["is_pos"]:
                    fm_cons.append(F.mse_loss(pose[i].unsqueeze(0), refined.unsqueeze(0)))
                    with torch.no_grad():
                        a, b = pose_losses(refined.unsqueeze(0), gt[i].unsqueeze(0))
                    dt.append(a); dq.append(b)
            fm_crit = torch.stack(fm_crit).mean()
            loss = loss + self.fm_weight * fm_crit
            logs["fm_critic_bce"] = fm_crit
            if fm_cons:
                cons = torch.stack(fm_cons).mean()
                loss = loss + self.consistency_weight * cons
                logs["fm_consistency"] = cons
                logs["diag_fm_trans"] = torch.stack(dt).mean()
                logs["diag_fm_quat"] = torch.stack(dq).mean()
        for k, v in logs.items():
            self.log(f"{stage}/{k}", v, batch_size=B)
        return loss

    # ---------------------------------------------------------------- tracing
    def _fm_subset(self, parts, sel, ref_pos, init_poses, from_noise=False):
        """
        Run the frozen GARF denoiser on the selected subset.
        parts: list of fragment dicts (local pts/nrm/scale, GT pose).
        sel:   fragment indices, sel[ref_pos] is the reference.
        init_poses: (n,7) search first-pose estimates (ref row = GT).
        Returns final poses (n,7) float32.
        """
        dev = self.device
        n = len(sel)
        pcs = torch.cat([parts[i]["pts"] for i in sel], 0).to(dev)
        nms = torch.cat([parts[i]["nrm"] for i in sel], 0).to(dev)
        counts = torch.tensor([[len(parts[i]["pts"]) for i in sel]],
                              device=dev, dtype=torch.long)
        gt = torch.stack([parts[i]["pose"] for i in sel], 0).to(dev)
        ref = torch.zeros(1, n, dtype=torch.bool, device=dev)
        ref[0, ref_pos] = True
        data = {
            "pointclouds": pcs.unsqueeze(0),
            "pointclouds_normals": nms.unsqueeze(0),
            "fracture_surface_gt": torch.zeros(1, pcs.shape[0],
                                               dtype=torch.int8, device=dev),
            "points_per_part": counts,
            "scale": torch.tensor(
                [[[float(parts[i]["scale"])] for i in sel]], device=dev),
            "translations": gt[:, :3].unsqueeze(0),
            "quaternions": gt[:, 3:].unsqueeze(0),
            "ref_part": ref,
            "graph": torch.ones(1, n, n, dtype=torch.bool, device=dev),
            "num_parts": torch.tensor([n], device=dev),
            "redundancy": torch.zeros(1, device=dev, dtype=torch.long),
        }
        pv = counts != 0
        x = init_poses.clone().to(dev)
        if from_noise:
            x = torch.randn_like(x)
            q = torch.randn(n, 4, device=dev)
            x[:, 3:] = q / (q.norm(dim=-1, keepdim=True) + 1e-8)
        x[ref_pos] = gt[ref_pos]
        x = x.half()  # shape: (n, 7)
        with torch.no_grad():
            latent = self.garf._extract_features(data)
            sched = self.garf.val_noise_scheduler
            sched.set_timesteps(
                self.garf.inference_config.get("num_inference_steps", 20))
            gt_h = gt.half()
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=dev.type == "cuda"):
                for t in sched.timesteps:
                    ts = t.reshape(-1).repeat(n).to(dev)
                    out = self.garf.denoiser(
                        x=x, timesteps=ts, latent=latent, part_valids=pv,
                        scale=data["scale"][pv], ref_part=ref[pv])
                    x = sched.step(out["pred"], t, x).prev_sample
                    x[ref_pos] = gt_h[ref_pos]
        return x.float()

    @staticmethod
    def _frag_cd(pts, nrm, scale, pred, gt):
        """Symmetric Chamfer distance of one fragment under pred vs GT pose."""
        w, _ = apply_pose(pts, nrm, pred[:3], pred[3:], scale)
        g, _ = apply_pose(pts, nrm, gt[:3], gt[3:], scale)
        d = torch.cdist(w, g)
        return (d.min(1)[0].mean() + d.min(0)[0].mean()).item() / 2.0

    @staticmethod
    def _to_zup(pts):
        """Convert GARF Y-up world coordinates to Z-up (+90 deg around X)."""
        return torch.stack([pts[:, 0], -pts[:, 2], pts[:, 1]], dim=-1)

    @staticmethod
    def _write_ply(path, pts, rgb_float):
        """Export an (N, 3) tensor/array with RGB color to a binary PLY file."""
        p_np = pts.detach().cpu().numpy() if torch.is_tensor(pts) else np.asarray(pts)
        rgb = np.clip(np.asarray(rgb_float[:3]) * 255.0, 0, 255).astype(np.uint8)
        rgba = np.column_stack([
            np.tile(rgb, (len(p_np), 1)),
            np.full((len(p_np), 1), 255, dtype=np.uint8),
        ])
        trimesh.PointCloud(p_np, rgba).export(str(path))

    def _save_ply_artifacts(self, ply_dir, pool, sel, init_poses, final_poses, target_obj_id):
        """Save individual fragment PLYs and full assembly PLYs (GT, init, final)."""
        ply_dir.mkdir(parents=True, exist_ok=True)
        n_sel = len(sel)

        # 1. Save individual selected fragments (GT, search init, FM final)
        gt_pts_all, gt_cols_all = [], []
        init_pts_all, init_cols_all = [], []
        final_pts_all, final_cols_all = [], []

        for li, pid in enumerate(sel):
            p = pool[pid]
            col = plt.cm.hsv(li / max(n_sel, 1))[:3]
            tag = f"{p['obj_name']}_P{p['idx']:02d}"

            w_init, _ = apply_pose(p["pts"], p["nrm"], init_poses[li, :3], init_poses[li, 3:], p["scale"])
            w_init = self._to_zup(w_init)
            self._write_ply(ply_dir / f"sel_{li:02d}_{tag}_init.ply", w_init, col)
            init_pts_all.append(w_init.cpu().numpy())
            init_cols_all.append(np.tile(col, (len(w_init), 1)))

            w_final, _ = apply_pose(p["pts"], p["nrm"], final_poses[li, :3], final_poses[li, 3:], p["scale"])
            w_final = self._to_zup(w_final)
            self._write_ply(ply_dir / f"sel_{li:02d}_{tag}_final.ply", w_final, col)
            final_pts_all.append(w_final.cpu().numpy())
            final_cols_all.append(np.tile(col, (len(w_final), 1)))

        # 2. Save all ground-truth fragments of the target pot
        target_parts = [p for p in pool if p["obj_id"] == target_obj_id]
        for ti, p in enumerate(target_parts):
            col = plt.cm.hsv(ti / max(len(target_parts), 1))[:3]
            w_gt, _ = apply_pose(p["pts"], p["nrm"], p["pose"][:3], p["pose"][3:], p["scale"])
            w_gt = self._to_zup(w_gt)
            self._write_ply(ply_dir / f"gt_{ti:02d}_{p['obj_name']}_P{p['idx']:02d}.ply", w_gt, col)
            gt_pts_all.append(w_gt.cpu().numpy())
            gt_cols_all.append(np.tile(col, (len(w_gt), 1)))

        def _export_merged(out_file, pts_list, cols_list):
            if not pts_list:
                return
            P = np.concatenate(pts_list, axis=0)
            C = np.clip(np.concatenate(cols_list, axis=0) * 255.0, 0, 255).astype(np.uint8)
            rgba = np.column_stack([C, np.full((len(P), 1), 255, dtype=np.uint8)])
            trimesh.PointCloud(P, rgba).export(str(out_file))

        _export_merged(ply_dir / "assembly_gt.ply", gt_pts_all, gt_cols_all)
        _export_merged(ply_dir / "assembly_init.ply", init_pts_all, init_cols_all)
        _export_merged(ply_dir / "assembly_final.ply", final_pts_all, final_cols_all)

    def _expand_mcts_node(self, pool, state, V_pool, base_beam_width=2):
        """
        Expand an MCTS node with:
        1. Wide branching (`early_beam_width=4`) for the first `early_beam_depth=2`
           expansions (depth 0 and depth 1) so early mating sherds are not missed.
        2. Probability-based pruning at depth >= early_beam_depth to drop distractors.
        3. Subtree permanent exclusion (`excluded`) once >= 2 sherds are assembled.
        """
        depth = state["depth"]
        cur_sel = state["sel"]
        excluded = set(state.get("excluded", ()))

        rem = [i for i in range(V_pool) if i not in cur_sel and i not in excluded]
        if not rem:
            return []

        a_pts, a_nrm = merge_world(pool, cur_sel)
        af = encode_clouds(self.fe, [a_pts], [a_nrm])[0]
        axyz, atok = sample_tokens(a_pts, af, self.K)
        node_stop_prob = float(torch.sigmoid(
            self.scorer.stop_logit(axyz.unsqueeze(0), atok.unsqueeze(0))
        ).item())

        ax = axyz.unsqueeze(0).expand(len(rem), -1, -1)
        at = atok.unsqueeze(0).expand(len(rem), -1, -1)
        cx = torch.stack([pool[c]["tokens"][0] for c in rem])
        ct = torch.stack([pool[c]["tokens"][1] for c in rem])

        logit, pred_pose, cls = self.scorer(ax, at, cx, ct)
        adj_probs = torch.sigmoid(logit)
        crit_probs = self.scorer.critic(cls, pred_pose)
        comb_probs = torch.sqrt((adj_probs * crit_probs).clamp_min(1e-8)).tolist()

        scored = sorted(
            [(rem[j], float(comb_probs[j]), pred_pose[j]) for j in range(len(rem))],
            key=lambda x: x[1],
            reverse=True,
        )

        # Subtree permanent exclusion: once assembly has >= 2 fragments, fragments with
        # negligible compatibility (< 0.15) are pruned from all descendants of this branch.
        very_low = {pid for pid, prob, _ in scored if prob < 0.15 and len(cur_sel) >= 2}
        child_excluded = excluded | very_low

        # First 2 expansions (depth 0 -> 1 and depth 1 -> 2) keep 4 child branches
        if depth < self.early_beam_depth:
            k_target = self.early_beam_width
            kept = scored[:k_target]
        else:
            k_target = base_beam_width
            best_prob = scored[0][1]
            # If no plausible mating sherd remains and STOP head is confident, terminate branch
            if best_prob < self.min_expand_prob and node_stop_prob >= 0.45:
                return []
            rel_floor = max(self.min_expand_prob, 0.65 * best_prob)
            kept = [c for c in scored if c[1] >= rel_floor][:k_target]
            if not kept:
                kept = [scored[0]]

        return [
            {
                "pid": pid,
                "prob": prob,
                "init_pose": init_pose,
                "excluded": child_excluded,
                "stop_prob": node_stop_prob,
            }
            for pid, prob, init_pose in kept
        ]

    def _run_mcts_tree_trace(self, pool, ref_pid, target_obj_id, max_steps, beam_width=2):
        """
        Iterative tree expansion over the MIXED fragment pool using `_expand_mcts_node`
        (4 children for depth < 2, probability pruning & subtree exclusion thereafter).
        """
        P_total = len(pool)
        ref_pose = pool[ref_pid]["pose"].detach().clone()
        nodes = [{
            "id": 0,
            "parent": None,
            "depth": 0,
            "added_pid": ref_pid,
            "added_short": f"P{pool[ref_pid]['idx']}",
            "is_target": True,
            "sel": [ref_pid],
            "excluded": set(),
            "poses": [ref_pose],
            "fm_poses": ref_pose.unsqueeze(0),
            "score": 1.0,
            "stop_prob": 0.0,
            "chosen": True,
        }]
        edges = []
        frontier = [0]
        best_leaf = 0

        for step in range(max_steps):
            next_candidates = []
            for nid in frontier:
                cur_state = nodes[nid]
                cur_sel = cur_state["sel"]
                cur_poses = cur_state["poses"]

                children = self._expand_mcts_node(
                    pool, cur_state, P_total, base_beam_width=beam_width
                )
                if children:
                    nodes[nid]["stop_prob"] = children[0]["stop_prob"]
                else:
                    a_pts, a_nrm = merge_world(pool, cur_sel)
                    af = encode_clouds(self.fe, [a_pts], [a_nrm])[0]
                    axyz, atok = sample_tokens(a_pts, af, self.K)
                    nodes[nid]["stop_prob"] = float(torch.sigmoid(
                        self.scorer.stop_logit(axyz.unsqueeze(0), atok.unsqueeze(0))
                    ).item())
                    continue

                for ch in children:
                    c = ch["pid"]
                    child_id = len(nodes)
                    is_tgt = (pool[c]["obj_id"] == target_obj_id)
                    short_lbl = f"P{pool[c]['idx']}" if is_tgt else f"{pool[c]['obj_name']}:P{pool[c]['idx']}"
                    child_sel = cur_sel + [c]
                    child_poses = cur_poses + [ch["init_pose"].detach().clone()]

                    init_sub = torch.stack(child_poses, dim=0)
                    fm_sub = self._fm_subset(pool, child_sel, 0, init_sub, from_noise=False)

                    nodes.append({
                        "id": child_id,
                        "parent": nid,
                        "depth": step + 1,
                        "added_pid": c,
                        "added_short": short_lbl,
                        "is_target": is_tgt,
                        "sel": child_sel,
                        "excluded": ch["excluded"],
                        "poses": child_poses,
                        "fm_poses": fm_sub.detach(),
                        "score": ch["prob"],
                        "stop_prob": 0.0,
                        "chosen": False,
                    })
                    edges.append({
                        "from": nid,
                        "to": child_id,
                        "added_short": short_lbl,
                        "is_target": is_tgt,
                        "score": ch["prob"],
                        "chosen": False,
                    })
                    next_candidates.append((ch["prob"], child_id))

            if not next_candidates:
                break
            next_candidates.sort(key=lambda x: x[0], reverse=True)
            keep_w = self.early_beam_width if (step + 1) < self.early_beam_depth else beam_width
            frontier = [cid for _, cid in next_candidates[:keep_w]]
            best_leaf = frontier[0]

        win_ids = []
        curr = best_leaf
        while curr is not None:
            nodes[curr]["chosen"] = True
            win_ids.append(curr)
            curr = nodes[curr]["parent"]
        win_ids.reverse()
        win_set = set(win_ids)
        for e in edges:
            if e["from"] in win_set and e["to"] in win_set:
                e["chosen"] = True

        chosen = [nodes[nid]["added_pid"] for nid in win_ids[1:]]
        first_poses = {nodes[nid]["added_pid"]: nodes[nid]["poses"][-1] for nid in win_ids[1:]}
        tree_data = {
            "nodes": [
                {
                    "id": n["id"],
                    "parent": n["parent"],
                    "depth": n["depth"],
                    "added_pid": n["added_pid"],
                    "added_short": n["added_short"],
                    "is_target": n["is_target"],
                    "sel": n["sel"],
                    "fragment_labels": [
                        f"{pool[pid]['obj_name']}:P{pool[pid]['idx']}" for pid in n["sel"]
                    ],
                    "score": n["score"],
                    "stop_prob": n["stop_prob"],
                    "chosen": n["chosen"],
                }
                for n in nodes
            ],
            "edges": edges,
            "winning_node_ids": win_ids,
            "_render_nodes": nodes,
        }
        return chosen, first_poses, tree_data

    def _render_node_thumbnail(self, pool, node, target_obj_id, global_center, global_half):
        """
        Render a composite card for a single tree node:
          - Left half: Grid of individual fragments selected in this node
          - Right half: Flow-matched 3D assembly of those fragments
        Returns an (H, W, 4) uint8 RGBA numpy array.
        """
        sel = node["sel"]
        fm_poses = node["fm_poses"]
        n_frags = len(sel)

        ncols = min(3, max(1, int(np.ceil(np.sqrt(n_frags)))))
        nrows = int(np.ceil(n_frags / ncols))

        fig = plt.figure(figsize=(5.4, 2.7), dpi=115)
        outer = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.06)

        # --- LEFT: Grid of individual fragments in this node ---
        left_gs = outer[0, 0].subgridspec(nrows, ncols, wspace=0.08, hspace=0.22)
        for idx_cell in range(nrows * ncols):
            ax_c = fig.add_subplot(left_gs[idx_cell // ncols, idx_cell % ncols], projection="3d")
            ax_c.set_axis_off()
            if idx_cell >= n_frags:
                continue
            pid = sel[idx_cell]
            p = pool[pid]
            col = plt.cm.hsv(idx_cell / max(n_frags, 1))
            w_iso = self._to_zup(p["pts"] * p["scale"]).cpu().numpy()
            if len(w_iso) > 900:
                w_iso = w_iso[:: max(1, len(w_iso) // 900)]
            c0 = w_iso.mean(0)
            r0 = float(np.abs(w_iso - c0).max()) * 1.15 + 1e-6
            ax_c.scatter(w_iso[:, 0], w_iso[:, 1], w_iso[:, 2], c=[col], s=2.2, alpha=0.92, depthshade=False)
            ax_c.set_xlim(c0[0] - r0, c0[0] + r0)
            ax_c.set_ylim(c0[1] - r0, c0[1] + r0)
            ax_c.set_zlim(c0[2] - r0, c0[2] + r0)
            try:
                ax_c.set_box_aspect((1, 1, 1))
            except Exception:
                pass
            ax_c.view_init(elev=22, azim=-90)
            is_tgt = (p["obj_id"] == target_obj_id)
            lbl = f"P{p['idx']}" if is_tgt else f"{p['obj_name'][:6]}:P{p['idx']}"
            ax_c.set_title(
                lbl,
                fontsize=6.5,
                fontweight="bold",
                color="#1b7837" if is_tgt else "#b2182b",
                pad=0,
            )

        # --- RIGHT: Flow-matched assembly for this node ---
        ax_fm = fig.add_subplot(outer[0, 1], projection="3d")
        for li, pid in enumerate(sel):
            p = pool[pid]
            pose = fm_poses[li].to(p["pts"].device)
            w_fm, _ = apply_pose(p["pts"], p["nrm"], pose[:3], pose[3:], p["scale"])
            w_fm = self._to_zup(w_fm).cpu().numpy()
            if len(w_fm) > 1200:
                w_fm = w_fm[:: max(1, len(w_fm) // 1200)]
            col = plt.cm.hsv(li / max(n_frags, 1))
            ax_fm.scatter(w_fm[:, 0], w_fm[:, 1], w_fm[:, 2], c=[col], s=2.2, alpha=0.92, depthshade=False)

        ax_fm.set_xlim(global_center[0] - global_half, global_center[0] + global_half)
        ax_fm.set_ylim(global_center[1] - global_half, global_center[1] + global_half)
        ax_fm.set_zlim(global_center[2] - global_half, global_center[2] + global_half)
        try:
            ax_fm.set_box_aspect((1, 1, 1))
        except Exception:
            pass
        ax_fm.view_init(elev=22, azim=-90)
        ax_fm.set_axis_off()
        ax_fm.set_title("Flow-Matched", fontsize=7.5, fontweight="bold", color="#222222", pad=2)

        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.88)
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba()).copy()
        plt.close(fig)
        return rgba

    @staticmethod
    def _compute_pyramid_positions(nodes, edges, x_step=6.8, y_step=4.8):
        """
        Compute balanced pyramid (x, y) coordinates using contour merging with
        clean horizontal padding so cards never touch or become excessively wide.
        """
        children = {n["id"]: [] for n in nodes}
        for e in edges:
            children[e["from"]].append(e["to"])
        for nid in children:
            children[nid].sort()

        def _layout(nid, depth):
            ch = children[nid]
            y = -float(depth) * y_step
            if not ch:
                return {nid: (0.0, y)}, [0.0], [0.0]

            sub_results = [_layout(cid, depth + 1) for cid in ch]
            merged = {}
            cur_left, cur_right = [], []

            for idx, (s_pos, s_left, s_right) in enumerate(sub_results):
                if idx == 0:
                    shift = 0.0
                    cur_left = list(s_left)
                    cur_right = list(s_right)
                else:
                    overlap_d = min(len(cur_right), len(s_left))
                    shift = max(
                        cur_right[d] - s_left[d] + x_step
                        for d in range(overlap_d)
                    )
                    shift = max(shift, x_step * 0.85)

                    max_d = max(len(cur_left), len(s_left))
                    new_left, new_right = [], []
                    for d in range(max_d):
                        l_val = cur_left[d] if d < len(cur_left) else (s_left[d] + shift)
                        r_val = (s_right[d] + shift) if d < len(s_right) else cur_right[d]
                        new_left.append(l_val)
                        new_right.append(r_val)
                    cur_left, cur_right = new_left, new_right

                for k, (kx, ky) in s_pos.items():
                    merged[k] = (kx + shift, ky)

            parent_x = 0.5 * (merged[ch[0]][0] + merged[ch[-1]][0])
            for k in merged:
                merged[k] = (merged[k][0] - parent_x, merged[k][1])

            merged[nid] = (0.0, y)
            left_contour = [0.0] + [x - parent_x for x in cur_left]
            right_contour = [0.0] + [x - parent_x for x in cur_right]
            return merged, left_contour, right_contour

        pos, _, _ = _layout(0, 0)
        return pos

    @classmethod
    def _compute_radial_positions(
        cls, nodes, edges, r_inner=23.0, r_step=11.2, card_w=17.5, card_h=10.5
    ):
        """
        Compute a compact, evenly distributed 360° radial tree with zero overlaps:
        - Uses rank-equalized polar angles blended with pyramid ordering so branches
          fill all four quadrants evenly without leaving empty hemispheres.
        - Uses tight ring spacing (`r_inner=23.0`, `r_step=11.2`) + 2D rectangular
          box separation so cards are large, legible, and cleanly spaced.
        """
        if len(nodes) <= 1:
            return {0: (0.0, 0.0)}, float(r_inner), float(r_step)

        pyr_pos = cls._compute_pyramid_positions(nodes, edges, x_step=1.0, y_step=1.0)
        depth_map = {n["id"]: n["depth"] for n in nodes}

        non_root_nodes = [n for n in nodes if n["depth"] > 0]
        # Sort by pyramid X (breaking ties by depth/id) to equalize angular density across 360°
        ordered = sorted(non_root_nodes, key=lambda n: (pyr_pos[n["id"]][0], n["depth"], n["id"]))
        xs = [pyr_pos[n["id"]][0] for n in ordered]
        x_min, x_max = min(xs), max(xs)
        x_span = max(x_max - x_min, 1e-6)

        rank_angle = {}
        m = len(ordered)
        for idx, n in enumerate(ordered):
            u_rank = (idx + 0.5) / float(m) - 0.5
            u_pyr = (pyr_pos[n["id"]][0] - x_min) / x_span - 0.5
            u = 0.65 * u_rank + 0.35 * u_pyr
            rank_angle[n["id"]] = (np.pi / 2.0) - u * (2.0 * np.pi)

        by_depth = {}
        for n in non_root_nodes:
            by_depth.setdefault(n["depth"], []).append(n["id"])

        r_inner = max(float(r_inner), card_w * 1.32)
        r_step = max(float(r_step), card_h * 1.06)
        for d, d_ids in by_depth.items():
            req_r = (len(d_ids) * card_w * 1.15) / (2.0 * np.pi)
            if d == 1:
                r_inner = max(r_inner, req_r)
            else:
                r_step = max(r_step, (req_r - r_inner) / float(d - 1))

        def _ring_r(d):
            return 0.0 if d == 0 else (r_inner + float(d - 1) * r_step)

        pos = {0: (0.0, 0.0)}
        for n in non_root_nodes:
            nid = n["id"]
            theta = rank_angle[nid]
            r = _ring_r(n["depth"])
            pos[nid] = (r * float(np.cos(theta)), r * float(np.sin(theta)))

        # Tight 2D rectangular bounding-box relaxation (includes fixed ROOT at (0,0))
        all_ids = [n["id"] for n in nodes]
        pad_x = card_w * 1.05
        pad_y = card_h * 1.10

        for _ in range(350):
            moved = False
            for i in range(len(all_ids)):
                u = all_ids[i]
                ux, uy = pos[u]
                for j in range(i + 1, len(all_ids)):
                    v = all_ids[j]
                    vx, vy = pos[v]
                    dx = vx - ux
                    dy = vy - uy
                    ov_x = pad_x - abs(dx)
                    ov_y = pad_y - abs(dy)
                    if ov_x > 0 and ov_y > 0:
                        moved = True
                        sx = 1.0 if dx >= 0 else -1.0
                        sy = 1.0 if dy >= 0 else -1.0
                        if u == 0:
                            if ov_x < ov_y:
                                vx += ov_x * sx
                            else:
                                vy += ov_y * sy
                        elif v == 0:
                            if ov_x < ov_y:
                                ux -= ov_x * sx
                            else:
                                uy -= ov_y * sy
                        else:
                            if ov_x < ov_y:
                                push = 0.52 * ov_x * sx
                                ux -= push
                                vx += push
                            else:
                                push = 0.52 * ov_y * sy
                                uy -= push
                                vy += push

                        for nid, nx, ny in ((u, ux, uy), (v, vx, vy)):
                            if nid == 0:
                                continue
                            d = depth_map[nid]
                            r_target = _ring_r(d)
                            r_cur = float(np.hypot(nx, ny)) + 1e-6
                            r_min = max(r_inner * 0.85, r_target - 0.42 * r_step)
                            r_max = r_target + 0.42 * r_step
                            r_clamped = float(np.clip(r_cur, r_min, r_max))
                            scale = r_clamped / r_cur
                            pos[nid] = (nx * scale, ny * scale)
                        ux, uy = pos[u]
            if not moved:
                break

        return pos, r_inner, r_step

    def _draw_expansion_tree_visual(
        self, out_path, pool, render_nodes, edges, target_indices, title,
        layout="radial", card_cache=None
    ):
        """
        Render the visual MCTS expansion tree where every node displays:
          [Individual Fragments Grid]  |  [Flow-Matched Assembly]
        """
        from matplotlib.offsetbox import OffsetImage, AnnotationBbox

        target_obj_id = pool[target_indices[0]]["obj_id"]

        gt_cloud = []
        for pid in target_indices:
            p = pool[pid]
            w, _ = apply_pose(p["pts"], p["nrm"], p["pose"][:3], p["pose"][3:], p["scale"])
            gt_cloud.append(self._to_zup(w).cpu().numpy())
        gt_all = np.concatenate(gt_cloud, axis=0)
        g_center = gt_all.mean(0)
        g_half = float(np.abs(gt_all - g_center).max()) * 1.15 + 1e-6

        if card_cache is None:
            card_cache = {}
        for n in render_nodes:
            if n["id"] not in card_cache:
                card_cache[n["id"]] = self._render_node_thumbnail(
                    pool, n, target_obj_id, g_center, g_half
                )

        sample_img = next(iter(card_cache.values()))
        img_h_px, img_w_px = sample_img.shape[:2]
        aspect_hw = img_h_px / max(float(img_w_px), 1.0)

        by_depth = {}
        for n in render_nodes:
            by_depth.setdefault(n["depth"], []).append(n)

        max_d = max(by_depth.keys(), default=1)
        dpi = 180

        if layout == "radial":
            card_w_data = 17.5
            card_h_data = card_w_data * aspect_hw + 2.1
            pos, r_inner, r_step = self._compute_radial_positions(
                render_nodes,
                edges,
                r_inner=23.0,
                r_step=11.2,
                card_w=card_w_data,
                card_h=card_h_data,
            )
            xs = [p[0] for p in pos.values()]
            ys = [p[1] for p in pos.values()]
            pad_margin = card_w_data * 0.65
            x_lo, x_hi = min(xs) - pad_margin, max(xs) + pad_margin
            y_lo, y_hi = min(ys) - pad_margin, max(ys) + pad_margin
            span_x = max(x_hi - x_lo, 1e-6)
            span_y = max(y_hi - y_lo, 1e-6)

            fig_w = 34.0
            fig_h = fig_w * (span_y / span_x)
            fig, ax = plt.subplots(figsize=(fig_w, fig_h))
            ax.set_xlim(x_lo, x_hi)
            ax.set_ylim(y_lo, y_hi)
            ax.set_aspect("equal")

            # Exact zoom so rendered card width in points equals card_w_data
            pts_per_data = (fig_w * 72.0) / span_x
            card_zoom = (card_w_data * pts_per_data) / float(img_w_px)

            for d in range(1, max_d + 1):
                ring = plt.Circle(
                    (0.0, 0.0), r_inner + (d - 1) * r_step,
                    color="#e4e4e4", fill=False, linestyle="--", linewidth=0.9, zorder=0
                )
                ax.add_patch(ring)
            card_anchor_dy = -0.35 * (card_w_data * aspect_hw)
            cap_y_offset = card_anchor_dy - 0.45
        elif layout == "pyramid":
            x_step, y_step = 6.8, 4.8
            pos = self._compute_pyramid_positions(render_nodes, edges, x_step=x_step, y_step=y_step)
            xs = [p[0] for p in pos.values()]
            ys = [p[1] for p in pos.values()]
            fig_w = min(48.0, max(20.0, (max(xs) - min(xs) + x_step) * 0.78))
            fig_h = min(40.0, max(14.0, (max_d + 1) * 3.8))
            fig, ax = plt.subplots(figsize=(fig_w, fig_h))
            ax.set_xlim(min(xs) - 4.0, max(xs) + 4.0)
            ax.set_ylim(min(ys) - 2.4, max(ys) + 2.2)
            card_zoom = 0.46
            card_anchor_dy = -1.05
            cap_y_offset = -1.25
        else:
            x_step, y_step = 6.8, 4.8
            pos = {}
            for d, d_nodes in by_depth.items():
                w = len(d_nodes)
                for idx, n in enumerate(d_nodes):
                    pos[n["id"]] = ((idx - (w - 1) / 2.0) * x_step, -float(d) * y_step)
            xs = [p[0] for p in pos.values()]
            ys = [p[1] for p in pos.values()]
            fig_w = min(48.0, max(20.0, (max(xs) - min(xs) + x_step) * 0.78))
            fig_h = min(40.0, max(14.0, (max_d + 1) * 3.8))
            fig, ax = plt.subplots(figsize=(fig_w, fig_h))
            ax.set_xlim(min(xs) - 4.0, max(xs) + 4.0)
            ax.set_ylim(min(ys) - 2.4, max(ys) + 2.2)
            card_zoom = 0.48
            card_anchor_dy = -1.08
            cap_y_offset = -1.28

        # 1. Draw tree edges with score badges
        for e in edges:
            x0, y0 = pos[e["from"]]
            x1, y1 = pos[e["to"]]
            is_win = e["chosen"]
            edge_col = "#d95f02" if is_win else ("#2b8cbe" if e["is_target"] else "#bbbbbb")
            ax.plot([x0, x1], [y0, y1],
                    color=edge_col,
                    lw=3.0 if is_win else 1.2,
                    alpha=0.95 if is_win else 0.55,
                    zorder=1)
            mx = x0 + 0.52 * (x1 - x0)
            my = y0 + 0.52 * (y1 - y0)
            ax.text(
                mx, my,
                f"+{e['added_short']} ({e['score']:.2f})",
                fontsize=6.8 if layout == "radial" else 7.8,
                fontweight="bold" if is_win else "normal",
                color="#b2182b" if is_win else "#333333",
                ha="center", va="center",
                bbox=dict(
                    boxstyle="round,pad=0.16",
                    fc="white",
                    ec=edge_col,
                    lw=1.2 if is_win else 0.7,
                    alpha=0.95,
                ),
                zorder=4,
            )

        # 2. Place dual-panel node cards (bottom-center anchored so caption sits strictly below)
        for n in render_nodes:
            x, y = pos[n["id"]]
            is_win = n["chosen"]
            card_img = card_cache[n["id"]]

            border_col = "#d95f02" if is_win else ("#2ca25f" if n["is_target"] else "#de2d26")
            bg_col = "#fff7ec" if is_win else "#ffffff"

            imagebox = OffsetImage(card_img, zoom=card_zoom)
            ab = AnnotationBbox(
                imagebox, (x, y + card_anchor_dy),
                box_alignment=(0.5, 0.0),
                frameon=True,
                pad=0.10,
                bboxprops=dict(
                    boxstyle="round,pad=0.16",
                    fc=bg_col,
                    ec=border_col,
                    lw=2.5 if is_win else 1.2,
                ),
                zorder=3,
            )
            ax.add_artist(ab)

            n_tgt = sum(1 for pid in n["sel"] if pool[pid]["obj_id"] == target_obj_id)
            prefix = "ROOT · " if n["id"] == 0 else f"N{n['id']} · "
            caption = f"{prefix}{n_tgt}/{len(n['sel'])} match · stop={n['stop_prob']:.2f}"
            ax.text(
                x, y + cap_y_offset, caption,
                fontsize=6.8 if layout == "radial" else 7.8,
                fontweight="bold" if is_win else "normal",
                color="#111111",
                ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.14", fc=bg_col, ec=border_col, lw=1.0, alpha=0.95),
                zorder=5,
            )

        ax.set_axis_off()
        ax.set_title(title, fontsize=15, fontweight="bold", pad=14)
        plt.tight_layout()
        plt.savefig(str(out_path), dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return card_cache

    def _save_fragments_grid_comparison(
        self, out_path, pool, sel, init_poses, final_poses, target_obj_id, cds, correct_flags
    ):
        """
        Save a high-resolution per-fragment comparison grid:
          Col 1: Isolated fragment piece (centered canonical Z-up view)
          Col 2: Search First Pose (highlighted in assembly context)
          Col 3: Flow-Matched Pose (highlighted in assembly context + CD metric)
        """
        n_sel = len(sel)
        if n_sel == 0:
            return

        # Shared Z-up bounding box from final assembly for consistent context framing
        ctx_clouds = []
        for li, pid in enumerate(sel):
            p = pool[pid]
            w_fin, _ = apply_pose(
                p["pts"], p["nrm"], final_poses[li, :3], final_poses[li, 3:], p["scale"]
            )
            ctx_clouds.append(self._to_zup(w_fin).cpu().numpy())
        all_ctx = np.concatenate(ctx_clouds, axis=0)
        asm_center = all_ctx.mean(0)
        asm_half = float(np.abs(all_ctx - asm_center).max()) * 1.15 + 1e-6

        fig = plt.figure(figsize=(15.5, max(3.6 * n_sel, 4.5)))
        col_titles = [
            "1. Isolated Fragment Piece",
            "2. Search First Pose (in Assembly)",
            "3. Flow-Matched Pose (Refined)",
        ]

        for li, pid in enumerate(sel):
            p = pool[pid]
            is_tgt = (p["obj_id"] == target_obj_id)
            col = plt.cm.hsv(li / max(n_sel, 1))[:3]
            role = "REF" if li == 0 else f"Step {li}"
            pot_tag = "TARGET" if is_tgt else "DISTRACTOR"
            status_tag = "OK" if correct_flags[li] else "MISALIGNED"
            frag_name = f"{p['obj_name']}:P{p['idx']}"

            # --- Col 1: Isolated fragment centered in its own bounding box ---
            ax0 = fig.add_subplot(n_sel, 3, li * 3 + 1, projection="3d")
            w_iso = self._to_zup(p["pts"] * p["scale"]).cpu().numpy()
            if len(w_iso) > 2500:
                w_iso = w_iso[:: max(1, len(w_iso) // 2500)]
            iso_c = w_iso.mean(0)
            iso_r = float(np.abs(w_iso - iso_c).max()) * 1.15 + 1e-6
            ax0.scatter(w_iso[:, 0], w_iso[:, 1], w_iso[:, 2], c=[col], s=3.0, alpha=0.9, depthshade=False)
            ax0.set_xlim(iso_c[0] - iso_r, iso_c[0] + iso_r)
            ax0.set_ylim(iso_c[1] - iso_r, iso_c[1] + iso_r)
            ax0.set_zlim(iso_c[2] - iso_r, iso_c[2] + iso_r)
            try:
                ax0.set_box_aspect((1, 1, 1))
            except Exception:
                pass
            ax0.view_init(elev=22, azim=-90)
            ax0.set_axis_off()
            t0 = f"{col_titles[0]}\n" if li == 0 else ""
            ax0.set_title(
                f"{t0}[{role}] {frag_name} ({pot_tag})",
                fontsize=9.5,
                fontweight="bold",
                color="#1b7837" if is_tgt else "#b2182b",
            )

            # --- Col 2: Search First Pose inside partial assembly (up to step li) ---
            ax1 = fig.add_subplot(n_sel, 3, li * 3 + 2, projection="3d")
            for prev_li in range(li + 1):
                pp = pool[sel[prev_li]]
                w_in, _ = apply_pose(
                    pp["pts"], pp["nrm"], init_poses[prev_li, :3], init_poses[prev_li, 3:], pp["scale"]
                )
                w_in = self._to_zup(w_in).cpu().numpy()
                if len(w_in) > 2000:
                    w_in = w_in[:: max(1, len(w_in) // 2000)]
                is_cur = (prev_li == li)
                ax1.scatter(
                    w_in[:, 0], w_in[:, 1], w_in[:, 2],
                    c=[col] if is_cur else [[0.65, 0.67, 0.70]],
                    s=3.2 if is_cur else 1.2,
                    alpha=0.95 if is_cur else 0.25,
                    depthshade=False,
                )
            ax1.set_xlim(asm_center[0] - asm_half, asm_center[0] + asm_half)
            ax1.set_ylim(asm_center[1] - asm_half, asm_center[1] + asm_half)
            ax1.set_zlim(asm_center[2] - asm_half, asm_center[2] + asm_half)
            try:
                ax1.set_box_aspect((1, 1, 1))
            except Exception:
                pass
            ax1.view_init(elev=22, azim=-90)
            ax1.set_axis_off()
            t1 = f"{col_titles[1]}\n" if li == 0 else ""
            ax1.set_title(f"{t1}{frag_name} — Initial Placement", fontsize=9.5)

            # --- Col 3: Flow-Matched Pose inside partial assembly (up to step li) ---
            ax2 = fig.add_subplot(n_sel, 3, li * 3 + 3, projection="3d")
            for prev_li in range(li + 1):
                pp = pool[sel[prev_li]]
                w_fm, _ = apply_pose(
                    pp["pts"], pp["nrm"], final_poses[prev_li, :3], final_poses[prev_li, 3:], pp["scale"]
                )
                w_fm = self._to_zup(w_fm).cpu().numpy()
                if len(w_fm) > 2000:
                    w_fm = w_fm[:: max(1, len(w_fm) // 2000)]
                is_cur = (prev_li == li)
                ax2.scatter(
                    w_fm[:, 0], w_fm[:, 1], w_fm[:, 2],
                    c=[col] if is_cur else [[0.65, 0.67, 0.70]],
                    s=3.2 if is_cur else 1.2,
                    alpha=0.95 if is_cur else 0.25,
                    depthshade=False,
                )
            ax2.set_xlim(asm_center[0] - asm_half, asm_center[0] + asm_half)
            ax2.set_ylim(asm_center[1] - asm_half, asm_center[1] + asm_half)
            ax2.set_zlim(asm_center[2] - asm_half, asm_center[2] + asm_half)
            try:
                ax2.set_box_aspect((1, 1, 1))
            except Exception:
                pass
            ax2.view_init(elev=22, azim=-90)
            ax2.set_axis_off()
            t2 = f"{col_titles[2]}\n" if li == 0 else ""
            ax2.set_title(
                f"{t2}CD={cds[li]:.4f} [{status_tag}]",
                fontsize=9.5,
                fontweight="bold",
                color="#1b7837" if correct_flags[li] else "#b2182b",
            )

        plt.tight_layout()
        plt.savefig(str(out_path), dpi=160, bbox_inches="tight")
        plt.close(fig)

    @torch.no_grad()
    def _save_validation_trace(self, batch, batch_idx):
        """
        Mixed-pool validation trace:
          - Pools ALL valid fragments across EVERY pot in the validation batch.
          - Runs CE ranking or MCTS tree expansion across the entire mixed pool.
          - Saves JSON trace, individual/merged PLY point clouds, high-res visual
            expansion tree PNG (with 3D fragment renders), 3-panel summary PNG, and GIF.
        """
        if (
            not self.val_trace_dir
            or batch_idx >= self.val_trace_samples
            or (self.trainer is not None and self.trainer.sanity_checking)
            or (self.current_epoch % self.val_trace_every_n_epochs != 0
                and self.current_epoch != (self.trainer.max_epochs - 1 if self.trainer else -1))
        ):
            return
        feats = extract_point_feats(self.fe, batch)
        ppp = batch["points_per_part"]
        B = ppp.shape[0]

        pool = []
        target_b = batch_idx % B
        target_obj_id = int(batch["index"][target_b])
        target_name = str(batch["name"][target_b]) if "name" in batch else f"obj{target_obj_id}"
        ref_pid = None

        for b in range(B):
            valid = torch.where(ppp[b] > 0)[0]
            if valid.numel() < 2:
                continue
            obj_id = int(batch["index"][b])
            obj_name = str(batch["name"][b]) if "name" in batch else f"obj{obj_id}"
            ref_local = int(torch.where(batch["ref_part"][b][valid])[0][0].item())
            for li, idx in enumerate(valid.tolist()):
                pts, nrm, s = part_slice(batch, b, idx)
                pf = part_feats(feats, ppp, b, idx)
                xyz, tok = sample_tokens(pts, pf, self.K)
                pid = len(pool)
                if b == target_b and li == ref_local:
                    ref_pid = pid
                pool.append({
                    "pid": pid,
                    "obj_id": obj_id,
                    "obj_name": obj_name,
                    "idx": idx,
                    "pts": pts,
                    "nrm": nrm,
                    "scale": s,
                    "pose": torch.cat([batch["translations"][b, idx],
                                       batch["quaternions"][b, idx]]),
                    "tokens": (xyz, tok),
                    "pooled": pf.mean(0),
                })

        if ref_pid is None or len(pool) < 2:
            return

        target_indices = [p["pid"] for p in pool if p["obj_id"] == target_obj_id]
        V_target = len(target_indices)
        V_pool = len(pool)
        max_place = self.val_trace_top_k if self.val_trace_top_k > 0 else (V_target - 1)

        tree_data = None
        if self.search_type == "ce":
            # Iterative greedy assembly expansion (matches training state distribution)
            cur_sel = [ref_pid]
            chosen = []
            cand_score_map = {}
            for _ in range(max_place):
                rem = [i for i in range(V_pool) if i not in cur_sel]
                if not rem:
                    break
                a_pts, a_nrm = merge_world(pool, cur_sel)
                af = encode_clouds(self.fe, [a_pts], [a_nrm])[0]
                axyz, atok = sample_tokens(a_pts, af, self.K)
                cx = torch.stack([pool[c]["tokens"][0] for c in rem])
                ct = torch.stack([pool[c]["tokens"][1] for c in rem])
                ax = axyz.unsqueeze(0).expand(len(rem), -1, -1)
                at = atok.unsqueeze(0).expand(len(rem), -1, -1)
                scores = torch.sigmoid(self.ce(ax, at, cx, ct)).tolist()
                best_j = max(range(len(rem)), key=lambda j: scores[j])
                best_c = rem[best_j]
                chosen.append(best_c)
                cur_sel.append(best_c)
                cand_score_map[f"{pool[best_c]['obj_name']}:P{pool[best_c]['idx']}"] = float(scores[best_j])
            sel = [ref_pid] + chosen
            init = torch.stack([pool[i]["pose"] for i in sel])
        else:
            chosen, first_poses, tree_data = self._run_mcts_tree_trace(
                pool, ref_pid, target_obj_id, max_steps=max_place, beam_width=2)
            cand_score_map = {
                f"{pool[n['added_pid']]['obj_name']}:P{pool[n['added_pid']]['idx']}": float(n["score"])
                for n in tree_data["nodes"] if n["chosen"] and n["depth"] > 0
            }
            sel = [ref_pid] + chosen
            init = torch.stack([pool[i]["pose"] for i in sel])
            for li, c in enumerate(chosen):
                init[li + 1] = first_poses[c]

        final = self._fm_subset(pool, sel, 0, init,
                                from_noise=(self.search_type == "ce"))

        cds = []
        correct_flags = []
        for li, pid in enumerate(sel):
            same_pot = (pool[pid]["obj_id"] == target_obj_id)
            cd = self._frag_cd(pool[pid]["pts"], pool[pid]["nrm"], pool[pid]["scale"],
                               final[li], pool[pid]["pose"])
            cds.append(cd)
            correct_flags.append(bool(same_pot and cd < 0.01))

        pa = sum(correct_flags) / V_target
        retrieval_prec = sum(pool[pid]["obj_id"] == target_obj_id for pid in sel) / len(sel)

        root = Path(self.val_trace_dir)
        root.mkdir(parents=True, exist_ok=True)
        stem = f"val_e{self.current_epoch:03d}_b{batch_idx}_{target_name}_mixed"

        # 1. Save PLY point clouds
        self._save_ply_artifacts(root / f"{stem}_ply", pool, sel, init, final, target_obj_id)
        self._save_fragments_grid_comparison(
            root / f"{stem}_fragments_grid.png",
            pool, sel, init, final, target_obj_id, cds, correct_flags,
        )

        # 2. Save visual MCTS expansion tree PNGs (beam, pyramid, and radial circle graph)
        if tree_data is not None:
            render_nodes = tree_data.pop("_render_nodes")
            cache = self._draw_expansion_tree_visual(
                root / f"{stem}_tree.png",
                pool,
                render_nodes,
                tree_data["edges"],
                target_indices,
                f"{target_name} (Mixed Pool: {V_pool} frags) — MCTS Expansion Tree (Beam View)",
                layout="beam",
            )
            self._draw_expansion_tree_visual(
                root / f"{stem}_tree_pyramid.png",
                pool,
                render_nodes,
                tree_data["edges"],
                target_indices,
                f"{target_name} (Mixed Pool: {V_pool} frags) — MCTS Expansion Tree (Pyramid View)",
                layout="pyramid",
                card_cache=cache,
            )
            self._draw_expansion_tree_visual(
                root / f"{stem}_tree_radial.png",
                pool,
                render_nodes,
                tree_data["edges"],
                target_indices,
                f"{target_name} (Mixed Pool: {V_pool} frags) — MCTS Expansion Tree (Radial Circle View)",
                layout="radial",
                card_cache=cache,
            )

        # 3. Save JSON trace
        trace = {
            "epoch": self.current_epoch,
            "search_type": self.search_type,
            "mode": "mixed_pool",
            "target_object": target_name,
            "target_num_fragments": V_target,
            "mixed_pool_total_fragments": V_pool,
            "num_selected": len(sel),
            "retrieval_precision": float(retrieval_prec),
            "part_acc": float(pa),
            "reference_fragment": f"{pool[ref_pid]['obj_name']}:P{pool[ref_pid]['idx']}",
            "candidate_scores": cand_score_map,
            "selection_order": [
                f"{pool[c]['obj_name']}:P{pool[c]['idx']}" for c in chosen
            ],
            "part_cd": {
                f"{pool[pid]['obj_name']}:P{pool[pid]['idx']}": cds[li]
                for li, pid in enumerate(sel)
            },
            "part_correct": {
                f"{pool[pid]['obj_name']}:P{pool[pid]['idx']}": correct_flags[li]
                for li, pid in enumerate(sel)
            },
        }
        if tree_data is not None:
            trace["expansion_tree"] = tree_data
        with open(f"{root}/{stem}.json", "w") as f:
            json.dump(trace, f, indent=2)

        # 4. Clean 3-panel assembly comparison PNG
        fig = plt.figure(figsize=(18, 6))
        axes = [fig.add_subplot(1, 3, k + 1, projection="3d") for k in range(3)]
        gt_target_poses = torch.stack([pool[pid]["pose"] for pid in target_indices])
        self._draw_assembly(axes[0], pool, target_indices, gt_target_poses,
                            target_name, f"GT target ({V_target}/{V_target})")
        self._draw_assembly(axes[1], pool, sel, init,
                            target_name, f"first pose ({len(sel)}/{V_pool} pool)")
        self._draw_assembly(axes[2], pool, sel, final,
                            target_name, f"FM RetP={retrieval_prec:.2f} PA={pa:.2f}")
        plt.tight_layout()
        plt.savefig(f"{root}/{stem}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

        # 5. Progressive placement GIF
        frames = [self._draw_assembly_frame(pool, sel, final, 1,
                                            f"reference | {target_name}")]
        for k in range(1, len(sel) + 1):
            frames.append(self._draw_assembly_frame(
                pool, sel, final, k,
                f"{k-1} placed / {V_pool-1} pool (RetP={retrieval_prec:.2f})"
            ))
        imageio.mimsave(f"{root}/{stem}.gif", frames, fps=3)
        print(f"[VAL TRACE] {target_name} (mixed pool={V_pool}): {len(sel)} selected, "
              f"RetP={retrieval_prec:.3f}, PA={pa:.3f} -> {root}/{stem}.*")

    def _draw_assembly(self, ax, parts, sel, poses, name, title):
        cloud = []
        for li, i in enumerate(sel):
            p = parts[i]
            w, _ = apply_pose(p["pts"], p["nrm"],
                              poses[li, :3], poses[li, 3:], p["scale"])
            w = self._to_zup(w)
            c = plt.cm.hsv(li / max(len(sel), 1))
            ax.scatter(w[:, 0].cpu(), w[:, 1].cpu(), w[:, 2].cpu(),
                       c=[c], s=2, alpha=0.8, depthshade=False)
            cloud.append(w.cpu().numpy())
        self._fix_axes(ax, np.concatenate(cloud, 0))
        ax.view_init(elev=22, azim=-90)
        ax.set_title(f"{name} — {title}", fontsize=10)

    def _draw_assembly_frame(self, parts, sel, poses, k, title):
        fig = plt.figure(figsize=(7, 7))
        ax = fig.add_subplot(111, projection="3d")
        cloud = []
        for li in range(k):
            p = parts[sel[li]]
            w, _ = apply_pose(p["pts"], p["nrm"],
                              poses[li, :3], poses[li, 3:], p["scale"])
            w = self._to_zup(w)
            ax.scatter(w[:, 0].cpu(), w[:, 1].cpu(), w[:, 2].cpu(),
                       c=[plt.cm.hsv(li / max(len(sel), 1))],
                       s=2, alpha=0.85, depthshade=False)
            cloud.append(w.cpu().numpy())
        self._fix_axes(ax, np.concatenate(cloud, 0))
        ax.view_init(elev=22, azim=-90)
        ax.set_axis_off()
        ax.set_title(title, fontsize=11, fontweight="bold")
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return img

    @staticmethod
    def _fix_axes(ax, pts):
        c = pts.mean(0)
        r = float(np.abs(pts - c).max()) * 1.1 + 1e-6
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_zlim(c[2] - r, c[2] + r)
        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass

    # ---------------------------------------------------------------- hooks
    def _shared(self, batch, stage):
        objects = self._gather(batch)
        if not objects:
            self.log(f"{stage}/skipped", 1.0, batch_size=1)
            return None
        if stage == "train":
            for o in objects:
                self.bank.push(o["obj"], o["parts"])
            self.log("train/bank_objects", float(len(self.bank)), batch_size=len(objects))
        loss = self._ce_loss(objects, stage) if self.search_type == "ce" \
            else self._tree_loss(objects, stage)
        if loss is None:
            self.log(f"{stage}/skipped", 1.0, batch_size=len(objects))
            return None
        self.log(f"{stage}_loss", loss, prog_bar=True, batch_size=len(objects))
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared(batch, "train")

    def validation_step(self, batch, batch_idx):
        with torch.no_grad():
            self._shared(batch, "val")
            self._save_validation_trace(batch, batch_idx)

    def configure_optimizers(self):
        head = self.ce if self.search_type == "ce" else self.scorer
        params = list(head.parameters()) + list(self.de.parameters())
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, self.trainer.max_epochs), eta_min=self.lr * 0.05
        )
        return {"optimizer": opt, "lr_scheduler": sched}


@hydra.main(version_base="1.3", config_path="./configs", config_name="train")
def main(cfg: DictConfig):
    if cfg.get("seed") is not None:
        L.seed_everything(int(cfg.seed), workers=True)
    torch.set_float32_matmul_precision("high")

    base = hydra.utils.instantiate(cfg.model)
    ckpt = torch.load(cfg.ckpt_path, map_location="cpu", weights_only=False)
    missing, unexpected = base.load_state_dict(ckpt["state_dict"], strict=False)
    print(f"[INFO] base GARF weights: {len(missing)} missing, {len(unexpected)} unexpected")
    if cfg.get("lora_ckpt"):
        base.enable_lora(ckpt_path=cfg.lora_ckpt)
        print(f"[INFO] LoRA: {cfg.lora_ckpt}")

    stype = cfg.search_type
    root = cfg.get("search_ckpt_dir", "output/search_checkpoints")
    val_trace_dir = f"{root}/{stype}/validation"
    
    model = SearchModule(
        base.feature_extractor,
        garf_model=base,
        search_type=stype,
        lr=cfg.get("search_lr", 1e-4),
        num_tokens=cfg.get("num_tokens", 128),
        d_model=cfg.get("d_model", 128),
        n_layers=cfg.get("n_layers", 2),
        n_heads=cfg.get("n_heads", 4),
        dropout=cfg.get("dropout", 0.1),
        max_expansions=cfg.get("max_expansions", 4),
        pairs_per_object=cfg.get("pairs_per_object", 8),
        bank_max_objects=cfg.get("bank_max_objects", 48),
        corrupt_prob=cfg.get("corrupt_prob", 0.2),
        distill_weight=cfg.get("distill_weight", 0.5),
        fm_pairs_per_step=cfg.get("fm_pairs_per_step", 2),
        fm_train_steps=cfg.get("fm_train_steps", 10),
        fm_weight=cfg.get("fm_weight", 1.0),
        consistency_weight=cfg.get("consistency_weight", 0.3),
        stop_weight=cfg.get("stop_weight", 1.0),
        complete_prob=cfg.get("complete_prob", 0.25),
        near_complete_prob=cfg.get("near_complete_prob", 0.25),
        query_per_object=cfg.get("query_per_object", 4),
        val_trace_dir=val_trace_dir,
        val_trace_samples=cfg.get("validation_trace_samples", 2),
        val_trace_top_k=cfg.get("validation_trace_top_k", 0),
        val_trace_every_n_epochs=cfg.get("val_trace_every_n_epochs", 5),
        min_expand_prob=cfg.get("min_expand_prob", 0.35),
        early_beam_width=cfg.get("early_beam_width", 4),
        early_beam_depth=cfg.get("early_beam_depth", 2),)

    datamodule = hydra.utils.instantiate(cfg.data)
    cbs = [ModelCheckpoint(dirpath=f"{root}/{stype}",
                           filename="best-epoch_{epoch:02d}-val_{val_loss:.4f}",
                           monitor="val_loss", mode="min",
                           save_last=True, save_top_k=3)]
    if cfg.get("early_stop_patience", 0) > 0:
        cbs.append(EarlyStopping(monitor="val_loss", mode="min",
                                 patience=int(cfg.early_stop_patience), min_delta=1e-4))
    
    trainer = L.Trainer(
        max_epochs=cfg.trainer.max_epochs, accelerator="gpu",
        devices=cfg.trainer.devices, num_nodes=cfg.trainer.get("num_nodes", 1),
        check_val_every_n_epoch=cfg.get("check_val_every_n_epoch", 1),
        accumulate_grad_batches=cfg.trainer.get("accumulate_grad_batches", 1),
        callbacks=cbs, log_every_n_steps=1)
    trainer.fit(model, datamodule=datamodule)
    print(f"[DONE] {stype} -> {root}/{stype}/")
    print(f"[DONE] Validation traces -> {val_trace_dir}/")


if __name__ == "__main__":
    main()