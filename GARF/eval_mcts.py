"""
Models 2 & 3: MCTS with adaCUR batch retrieval and a learned STOP action.

  ++search_mode=first_pose   loads search_type=mcts_fp
  ++search_mode=fm_plateau   loads search_type=mcts_fmp

Both REQUIRE a `ce` checkpoint: adaCUR approximates that cross-encoder, and
its retrieved batch is the tree's candidate set at every node. The tree
scorer supplies pose, critic and the completeness (stop) head.

Termination is decided by the stop head, not by a depth cap. Metrics are
GARF-identical over the full object: fragments the tree never placed keep an
identity pose and fail the Chamfer threshold. No filtering.
"""
import hydra
import torch
import lightning as L
from omegaconf import DictConfig, OmegaConf

from assembly.data.jomon.jomon_dataset import JomonDataset
from assembly.models.search.common import extract_point_feats, load_head
from assembly.models.search.tree_scorer import TreeSearchScorer
from assembly.models.search.cross_encoder import FragmentCrossEncoder, DualEncoder
from assembly.models.search.cur import CURIndex, BudgetCounter
from assembly.models.search.mcts import MCTSPlanner
from assembly.models.search.tracer import SearchTracer
from assembly.models.search import eval_common as E

if not OmegaConf.has_resolver("getIndex"):
    OmegaConf.register_new_resolver("getIndex", lambda lst, idx: lst[idx])

MODE_TYPE = {"first_pose": "mcts_fp", "fm_plateau": "mcts_fmp"}


class MCTSEvaluator(L.LightningModule):
    def __init__(self, garf, scorer, ce, de, train_dataset, mode="first_pose",
                 num_simulations=64, c_puct=1.5, max_depth=-1,
                 expansion_width=4, num_candidates=-1,
                 ce_budget=8, cur_rounds=4, cur_sampler="topk", cur_init="de",
                 anchor_queries=48, num_tokens=128,
                 fm_iters=4, fm_steps=20, fm_patience=2, fm_min_delta=0.005,
                 fm_noise=0.0, rollout_depth=0, mixed_pool=False,
                 flow_init_noise=0.03, anchor_free=False, seed=1116,
                 save_dir="traces"):
        super().__init__()
        self.garf = garf.eval()
        self.garf.inference_config["write_to_json"] = False
        self.garf.inference_config["save_assembly"] = False
        self.scorer, self.ce, self.de = scorer.eval(), ce.eval(), de.eval()
        self.train_dataset = train_dataset
        self.mode = mode
        self.num_simulations, self.c_puct, self.max_depth = num_simulations, c_puct, max_depth
        self.expansion_width, self.num_candidates = expansion_width, num_candidates
        self.ce_budget, self.cur_rounds = ce_budget, cur_rounds
        self.cur_sampler, self.cur_init = cur_sampler, cur_init
        self.n_anchors, self.K = anchor_queries, num_tokens
        self.fm_iters, self.fm_steps = fm_iters, fm_steps
        self.fm_patience, self.fm_min_delta, self.fm_noise = fm_patience, fm_min_delta, fm_noise
        self.rollout_depth, self.mixed_pool = rollout_depth, mixed_pool
        self.flow_init_noise, self.anchor_free = flow_init_noise, anchor_free
        self.seed = seed
        self.tracer = SearchTracer(save_dir, f"mcts_{mode}")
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
            parts = {it["gid"]: it for it in items}
            ref_gid = b * P + ref_idx
            cands = [it for it in items if it["gid"] != ref_gid]
            index = CURIndex.build(
                self.ce, anchors, [it["gid"] for it in cands],
                [it["tokens"] for it in cands],
                torch.stack([it["pooled"] for it in cands]).to(dev), dev)
            counter = BudgetCounter()
            planner = MCTSPlanner(
                self.scorer, self.ce, self.de, index,
                self.garf.feature_extractor, counter,
                garf=self.garf if self.mode == "fm_plateau" else None,
                num_simulations=self.num_simulations, c_puct=self.c_puct,
                max_depth=self.max_depth, expansion_width=self.expansion_width,
                num_candidates=self.num_candidates, ce_budget=self.ce_budget,
                cur_rounds=self.cur_rounds, cur_sampler=self.cur_sampler,
                cur_init=self.cur_init, num_tokens=self.K,
                refine_mode="fm_plateau" if self.mode == "fm_plateau" else "none",
                fm_iters=self.fm_iters, fm_steps=self.fm_steps,
                fm_patience=self.fm_patience, fm_min_delta=self.fm_min_delta,
                fm_noise=self.fm_noise, rollout_depth=self.rollout_depth,
                seed=self.seed + sid)
            res = planner.run(ref_gid, parts)
            for e in res["expand_log"]:
                self.tracer.record_mcts_expand(sid, e)
            selected = [g for g in res["placed"] if g != ref_gid]
            hits = len(set(selected) & target)
            prec = hits / max(len(selected), 1)
            rec = hits / max(len(target) - 1, 1)
            self.tracer.record_mcts_final(sid, name, ds_idx, res, prec, rec)
            self.log("test/sel_precision", prec)
            self.log("test/sel_recall", rec)
            self.log("test/n_placed", float(res["n_placed"]))
            self.log("test/stopped_early", float(res["stopped_early"]))
            self.log("test/ce_calls", float(res["ce_calls"]))
            self.log("test/fm_calls", float(res["fm_calls"]))

            keep = [ref_idx] + [g % P for g in selected
                                if g in target and g % P != ref_idx]
            fb = E.filter_batch(batch, b, keep, ref_idx)
            init = torch.zeros(1, len(keep), 7, device=dev)
            for li, gi in enumerate(keep):
                gid = b * P + gi
                if gi == ref_idx:
                    init[0, li, :3] = gt_t[b, gi]
                    init[0, li, 3:] = gt_q[b, gi]
                else:
                    init[0, li] = torch.as_tensor(res["poses"][gid], device=dev,
                                                  dtype=torch.float32)
            final, initial = E.flow_match(self.garf, fb, init,
                                          self.flow_init_noise, self.anchor_free)
            kt = torch.tensor(keep, device=dev, dtype=torch.long)
            pred_t[b, kt] = final[:, :3]
            pred_q[b, kt] = final[:, 3:]
            self.tracer.record_flow_matching_result(
                sid, keep,
                {g: initial[i].cpu().numpy() for i, g in enumerate(keep)},
                {g: final[i].cpu().numpy() for i, g in enumerate(keep)},
                {g: torch.cat([gt_t[b, g], gt_q[b, g]]).cpu().numpy() for g in keep},
                name, ds_idx)
        E.score_batch(self, batch, pred_t, pred_q, self.tracer, f"mcts_{self.mode}")

    def on_test_epoch_end(self):
        E.report(self, self.tracer, "mcts_traces.json", f"mcts_{self.mode}")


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

    mode = cfg.get("search_mode", "first_pose")
    if mode not in MODE_TYPE:
        raise ValueError(f"search_mode must be one of {list(MODE_TYPE)}")
    C = garf.feature_extractor.pc_feat_dim
    kw = dict(feat_dim=C, num_tokens=cfg.get("num_tokens", 128),
              d_model=cfg.get("d_model", 128), n_layers=cfg.get("n_layers", 2),
              n_heads=cfg.get("n_heads", 4))
    scorer = load_head(TreeSearchScorer(**kw), cfg.search_ckpt, "scorer",
                       expect_type=MODE_TYPE[mode])
    ce = load_head(FragmentCrossEncoder(**kw), cfg.ce_ckpt, "ce", expect_type="ce")
    de = load_head(DualEncoder(feat_dim=C), cfg.ce_ckpt, "de", expect_type="ce")

    ds_kwargs = OmegaConf.to_container(cfg.data, resolve=True)
    ds_kwargs.pop("_target_", None)
    train_ds = JomonDataset(split="train", **ds_kwargs)
    model = MCTSEvaluator(
        garf, scorer, ce, de, train_ds, mode=mode,
        num_simulations=cfg.get("num_simulations", 64),
        c_puct=cfg.get("c_puct", 1.5), max_depth=cfg.get("max_depth", -1),
        expansion_width=cfg.get("expansion_width", 4),
        num_candidates=cfg.get("num_candidates", -1),
        ce_budget=cfg.get("ce_budget", 8), cur_rounds=cfg.get("cur_rounds", 4),
        cur_sampler=cfg.get("cur_sampler", "topk"),
        cur_init=cfg.get("cur_init", "de"),
        anchor_queries=cfg.get("anchor_queries", 48),
        num_tokens=cfg.get("num_tokens", 128),
        fm_iters=cfg.get("fm_iters", 4), fm_steps=cfg.get("fm_steps", 20),
        fm_patience=cfg.get("fm_patience", 2),
        fm_min_delta=cfg.get("fm_min_delta", 0.005),
        fm_noise=cfg.get("fm_noise", 0.0),
        rollout_depth=cfg.get("rollout_depth", 0),
        mixed_pool=cfg.get("mixed_pool", False),
        flow_init_noise=cfg.get("flow_init_noise", 0.03),
        anchor_free=cfg.get("anchor_free", False),
        seed=int(cfg.get("seed", 1116)), save_dir=cfg.trace_save_dir)
    dm = hydra.utils.instantiate(cfg.data)
    model.tracer.record_run_config(ds_kwargs, {
        "search_mode": f"mcts_{mode}", "search_type": MODE_TYPE[mode],
        "num_simulations": model.num_simulations, "c_puct": model.c_puct,
        "max_depth": model.max_depth, "expansion_width": model.expansion_width,
        "num_candidates": model.num_candidates, "ce_budget": model.ce_budget,
        "cur_rounds": model.cur_rounds, "fm_iters": model.fm_iters,
        "mixed_pool": model.mixed_pool, "seed": model.seed})
    L.Trainer(accelerator="gpu", devices=cfg.trainer.devices,
              num_nodes=cfg.trainer.get("num_nodes", 1)).test(model, datamodule=dm)


if __name__ == "__main__":
    main()