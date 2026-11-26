"""
Model 1 evaluation: annCUR / adaCUR retrieval with the trained cross-encoder.

Arms (--search_method):
  adacur  adaptive multi-round anchoring under a B_CE budget
  anncur  one-shot anchors + re-rank with the remaining budget
  brute   exact CE over the whole pool (upper bound, |I| calls)
  de      dual-encoder retrieval, then the ENTIRE B_CE budget re-ranking
          (the paper's equal-budget DE baseline)

Search metric: Top-k Recall@B_CE against the brute-force exact CE ranking
(compute_recall adds eval-only CE calls).  Assembly metrics are GARF-identical:
selected + reference go through flow matching from random noise; unselected
fragments keep an identity pose and fail the Chamfer threshold.  No filtering.
"""
import random

import hydra
import torch
import lightning as L
from omegaconf import DictConfig, OmegaConf

from assembly.data.jomon.jomon_dataset import JomonDataset
from assembly.models.search.common import (
    part_slice, part_feats, extract_point_feats, encode_clouds, sample_tokens,
    load_head)
from assembly.models.search.cross_encoder import FragmentCrossEncoder, DualEncoder
from assembly.models.search.cur import (CURIndex, ExactCE, BudgetCounter,
                                        adacur_search, anncur_search,
                                        brute_search, de_rank)
from assembly.models.search.tracer import SearchTracer
import assembly.models.search.eval_common as E

if not OmegaConf.has_resolver("getIndex"):
    OmegaConf.register_new_resolver("getIndex", lambda lst, idx: lst[idx])


class RetrievalEvaluator(L.LightningModule):
    def __init__(self, garf, ce, de, train_dataset, method="adacur", top_k=5,
                 budget=24, rounds=5, sampler="topk", init="de",
                 anchor_queries=48, mixed_pool=False, compute_recall=True,
                 num_tokens=128, seed=1116, save_dir="traces"):
        super().__init__()
        self.garf = garf.eval()
        self.garf.inference_config["write_to_json"] = False
        self.garf.inference_config["save_assembly"] = False
        self.ce, self.de = ce.eval(), de.eval()
        self.train_dataset = train_dataset
        self.method, self.top_k = method, top_k
        self.budget, self.rounds, self.sampler, self.init = budget, rounds, sampler, init
        self.n_anchors, self.mixed_pool = anchor_queries, mixed_pool
        self.compute_recall, self.K, self.seed = compute_recall, num_tokens, seed
        self.tracer = SearchTracer(save_dir, f"retrieval_{method}")
        self.sid = 0
        self.acc_list, self.cd_list, self.rr_list, self.rt_list = [], [], [], []
        self._anchors = None

    def _anchor_tokens(self, device):
        if self._anchors is None:
            self._anchors = E.build_anchor_queries(
                self.train_dataset, self.n_anchors,
                self.garf.feature_extractor, self.K, device, self.seed)
            print(f"[INFO] {len(self._anchors)} train-split anchor queries")
        return self._anchors

    def test_step(self, batch, batch_idx):
        dev = batch["points_per_part"].device
        feats = extract_point_feats(self.garf.feature_extractor, batch)
        ppp = batch["points_per_part"]
        B, P = ppp.shape
        gt_t, gt_q = batch["translations"], batch["quaternions"]
        pred_t = torch.zeros(B, P, 3, device=dev)
        pred_q = torch.zeros(B, P, 4, device=dev); pred_q[..., 0] = 1.0
        anchors = self._anchor_tokens(dev)

        for b in range(B):
            if not bool((ppp[b] > 0).any()):
                continue
            sid = self.sid; self.sid += 1
            name, ds_idx = str(batch["name"][b]), int(batch["index"][b])
            items, target, ref_idx = E.build_pool(
                batch, b, feats, self.K, self.seed + sid, self.mixed_pool)
            ref_gid = b * P + ref_idx
            ref = next(it for it in items if it["gid"] == ref_gid)
            qxyz, qtok, qpool = E.world_query(
                self.garf.feature_extractor, ref, self.K, self.seed + sid)
            cands = [it for it in items if it["gid"] != ref_gid]
            index = CURIndex.build(self.ce, anchors, [it["gid"] for it in cands],
                                   [it["tokens"] for it in cands],
                                   torch.stack([it["pooled"] for it in cands]).to(dev),
                                   dev)
            counter = BudgetCounter()
            exact = ExactCE(self.ce, index, (qxyz, qtok), dev, counter)
            de_logits = de_rank(self.de, qpool, index, dev)
            gen = torch.Generator().manual_seed(self.seed + sid)
            log = []
            if self.method == "adacur":
                res = adacur_search(index, exact, self.budget, self.rounds,
                                    self.sampler, self.init, de_logits,
                                    generator=gen, round_log=log)
            elif self.method == "anncur":
                res = anncur_search(index, exact, self.budget, 0.5, self.init,
                                    de_logits, generator=gen, round_log=log)
            elif self.method == "brute":
                res = brute_search(index, exact)
            elif self.method == "de":
                order = torch.argsort(de_logits, descending=True).tolist()
                short = [index.item_ids[i] for i in order][:min(self.budget, len(index))]
                exact.score(short)
                res = {"ranked": sorted(short, key=lambda g: exact.cache[g], reverse=True),
                       "scores": {g: exact.cache[g] for g in short}}
            else:
                raise ValueError(self.method)
            for e in log:
                self.tracer.record_cur_round(sid, e)

            k = len(res["ranked"]) if self.top_k < 0 else min(self.top_k, len(res["ranked"]))
            selected = res["ranked"][:k]
            recall, truth = None, None
            if self.compute_recall and self.method != "brute":
                t_exact = ExactCE(self.ce, index, (qxyz, qtok), dev, BudgetCounter())
                truth = brute_search(index, t_exact)["ranked"][:k]
                recall = len(set(selected) & set(truth)) / max(k, 1)
            hits = len(set(selected) & target)
            prec = hits / max(len(selected), 1)
            rec = hits / max(len(target) - 1, 1)
            self.tracer.record_retrieval_result(
                sid, name, ds_idx, self.method, ref_gid, selected,
                {g: res["scores"].get(g, 0.0) for g in selected},
                self.budget, counter.calls, recall, truth, prec, rec)
            self.log("test/recall_at_budget", recall if recall is not None else 0.0)
            self.log("test/sel_precision", prec)
            self.log("test/ce_calls", float(counter.calls))

            keep = [ref_idx] + [g % P for g in selected
                                if g in target and g % P != ref_idx]
            fb = E.filter_batch(batch, b, keep, ref_idx)
            final, initial = E.flow_match(self.garf, fb)
            kt = torch.tensor(keep, device=dev, dtype=torch.long)
            pred_t[b, kt] = final[:, :3]
            pred_q[b, kt] = final[:, 3:]
            self.tracer.record_flow_matching_result(
                sid, keep,
                {g: initial[i].cpu().numpy() for i, g in enumerate(keep)},
                {g: final[i].cpu().numpy() for i, g in enumerate(keep)},
                {g: torch.cat([gt_t[b, g], gt_q[b, g]]).cpu().numpy() for g in keep},
                name, ds_idx)
        E.score_batch(self, batch, pred_t, pred_q, self.tracer, f"retrieval_{self.method}")

    def on_test_epoch_end(self):
        E.report(self, self.tracer, "retrieval_traces.json", f"retrieval_{self.method}")


@hydra.main(version_base="1.3", config_path="./configs", config_name="eval")
def main(cfg: DictConfig):
    if cfg.get("seed") is not None:
        L.seed_everything(int(cfg.seed), workers=True)
    torch.set_float32_matmul_precision("high")
    garf = hydra.utils.instantiate(cfg.model)
    garf.load_state_dict(torch.load(cfg.ckpt_path, map_location="cpu",
                                    weights_only=False)["state_dict"], strict=False)
    if cfg.get("lora_ckpt"):
        garf.enable_lora(ckpt_path=cfg.lora_ckpt)
        print(f"[INFO] LoRA: {cfg.lora_ckpt}")
    C = garf.feature_extractor.pc_feat_dim
    kw = dict(feat_dim=C, num_tokens=cfg.get("num_tokens", 128),
              d_model=cfg.get("d_model", 128), n_layers=cfg.get("n_layers", 2),
              n_heads=cfg.get("n_heads", 4))
    ce = load_head(FragmentCrossEncoder(**kw), cfg.search_ckpt, "ce", expect_type="ce")
    de = load_head(DualEncoder(feat_dim=C), cfg.search_ckpt, "de", expect_type="ce")

    ds_kwargs = OmegaConf.to_container(cfg.data, resolve=True)
    ds_kwargs.pop("_target_", None)
    train_ds = JomonDataset(split="train", **ds_kwargs)
    model = RetrievalEvaluator(
        garf, ce, de, train_ds,
        method=cfg.get("search_method", "adacur"),
        top_k=cfg.get("search_top_k", 5),
        budget=cfg.get("ce_budget", 24),
        rounds=cfg.get("cur_rounds", 5),
        sampler=cfg.get("cur_sampler", "topk"),
        init=cfg.get("cur_init", "de"),
        anchor_queries=cfg.get("anchor_queries", 48),
        mixed_pool=cfg.get("mixed_pool", False),
        compute_recall=cfg.get("compute_recall", True),
        num_tokens=cfg.get("num_tokens", 128),
        seed=int(cfg.get("seed", 1116)), save_dir=cfg.trace_save_dir)
    dm = hydra.utils.instantiate(cfg.data)
    model.tracer.record_run_config(ds_kwargs, {
        "search_mode": f"retrieval_{model.method}", "search_type": "ce",
        "budget": model.budget, "rounds": model.rounds, "sampler": model.sampler,
        "init": model.init, "top_k": model.top_k, "mixed_pool": model.mixed_pool,
        "anchor_queries": model.n_anchors, "seed": model.seed})
    L.Trainer(accelerator="gpu", devices=cfg.trainer.devices,
              num_nodes=cfg.trainer.get("num_nodes", 1)).test(model, datamodule=dm)


if __name__ == "__main__":
    main()