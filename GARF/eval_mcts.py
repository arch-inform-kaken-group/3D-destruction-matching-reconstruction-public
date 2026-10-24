import hydra
from omegaconf import DictConfig

import numpy as np
import torch
import pytorch_lightning as pl

from collections import Counter

from assembly.models.search.scorers import (
    ANNCURCrossEncoder,
    TreeSearchScorer,
    load_search_module,
    pool_part_features,
)
from assembly.models.search.tracer import SearchTracer


class AssemblyState:
    """
    One MCTS beam state.

    Attributes:
        asm_feat:
            Pooled feature descriptor for the current assembly.
        member_feats:
            Features of each fragment currently in the assembly.
            Shape: (M, C). Used by ANNCUR for pairwise compatibility scoring.
        asm_indices:
            Fragment indices currently in the assembly.
        score:
            Cumulative log-probability score.
        poses:
            Dictionary mapping fragment index -> first-pose estimate.
    """

    __slots__ = [
        "asm_feat",
        "member_feats",
        "asm_indices",
        "score",
        "poses",
    ]

    def __init__(self, asm_feat, member_feats, asm_indices, score, poses):
        self.asm_feat = asm_feat
        self.member_feats = member_feats
        self.asm_indices = asm_indices
        self.score = score
        self.poses = poses


class MCTSEvaluator(pl.LightningModule):
    def __init__(
        self,
        garf_model,
        mcts_ckpt,
        anncur_ckpt,
        beam_width=5,
        max_depth=5,
        anncur_weight=0.7,
        score_fusion="weighted",
        anncur_aggregation="mean",
        anncur_candidate_top_k=8,
        mc_dropout=True,
        feature_noise_std=0.02,
        flow_init_noise=0.03,
        save_dir="traces",
    ):
        super().__init__()

        self.garf_model = garf_model
        self.garf_model.eval()

        # Avoid nested GARF JSON/mesh dumping during search evaluation.
        if hasattr(self.garf_model, "inference_config") and self.garf_model.inference_config is not None:
            self.garf_model.inference_config["write_to_json"] = False
            self.garf_model.inference_config["save_assembly"] = False

        self.beam_width = beam_width
        self.max_depth = max_depth
        self.anncur_weight = anncur_weight
        self.score_fusion = score_fusion
        self.anncur_aggregation = anncur_aggregation
        self.anncur_candidate_top_k = anncur_candidate_top_k
        self.mc_dropout = mc_dropout
        self.feature_noise_std = feature_noise_std
        self.flow_init_noise = flow_init_noise

        feat_dim = self.garf_model.feature_extractor.pc_feat_dim

        # Tree-search first-pose estimator.
        self.scorer = load_search_module(
            TreeSearchScorer,
            mcts_ckpt,
            feat_dim=feat_dim,
        )

        # ANNCUR cross-encoder compatibility discriminator.
        self.anncur = load_search_module(
            ANNCURCrossEncoder,
            anncur_ckpt,
            feat_dim=feat_dim,
        )

        self.scorer.eval()
        self.anncur.eval()

        self.tracer = SearchTracer(save_dir, "mcts")
        self.sample_counter = 0

    def extract_feats(self, data_dict):
        """
        Extract pooled per-fragment features using the frozen GARF PTv3 encoder.
        """
        with torch.no_grad():
            out = self.garf_model.feature_extractor(data_dict)

        return pool_part_features(
            out["point"]["feat"],
            data_dict["points_per_part"],
        )

    def _enable_mc_dropout(self):
        """
        Enable stochasticity in the match heads for diverse beam exploration.
        """
        if self.mc_dropout:
            self.anncur.match_head.train()
            self.scorer.match_head.train()
        else:
            self.anncur.eval()
            self.scorer.eval()

    def _anncur_state_score(self, state, c_feat):
        """
        Use ANNCUR to score a candidate against the current assembly.

        Since ANNCUR was trained as a pairwise cross-encoder, we score the
        candidate against every fragment currently in the assembly and then
        aggregate.
        """
        if state.member_feats.shape[0] == 0:
            return torch.tensor(1.0, device=c_feat.device)

        q_feats = state.member_feats
        c_feats = c_feat.unsqueeze(0).expand(q_feats.shape[0], -1)

        if self.feature_noise_std > 0:
            q_feats = q_feats + torch.randn_like(q_feats) * self.feature_noise_std
            c_feats = c_feats + torch.randn_like(c_feats) * self.feature_noise_std

        logits = self.anncur(q_feats, c_feats)
        probs = torch.sigmoid(logits)

        if self.anncur_aggregation == "max":
            return probs.max()
        elif self.anncur_aggregation == "min":
            return probs.min()
        else:
            return probs.mean()

    def _fuse_scores(self, anncur_prob, tree_prob):
        anncur_prob = float(anncur_prob)
        tree_prob = float(tree_prob)

        if self.score_fusion == "anncur_only":
            return anncur_prob

        if self.score_fusion == "tree_only":
            return tree_prob

        if self.score_fusion == "product":
            return anncur_prob * tree_prob

        # Default: weighted
        return self.anncur_weight * anncur_prob + (1.0 - self.anncur_weight) * tree_prob

    def _filter_batch(self, batch, b, keep_indices, pts_per_part, ref_idx):
        """
        Create a filtered batch containing only selected fragments.
        """
        P = pts_per_part.shape[1]
        B = pts_per_part.shape[0]

        filtered = {}

        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                # Filter part-wise tensors: (B, P, ...)
                if v.dim() >= 2 and v.shape[1] == P and v.shape[0] == B:
                    filtered[k] = v[b : b + 1, keep_indices]

                # Filter batch-wise tensors: (B, ...)
                elif v.dim() >= 1 and v.shape[0] == B:
                    filtered[k] = v[b : b + 1]

                else:
                    filtered[k] = v

            elif isinstance(v, (list, tuple)):
                if len(v) == B:
                    filtered[k] = [v[b]]
                else:
                    filtered[k] = v

            else:
                filtered[k] = v

        filtered["points_per_part"] = pts_per_part[b : b + 1, keep_indices]

        filtered["ref_part"] = torch.zeros(
            1,
            len(keep_indices),
            dtype=torch.bool,
            device=pts_per_part.device,
        )

        keep_list = keep_indices.tolist()

        if ref_idx in keep_list:
            ref_local_idx = keep_list.index(ref_idx)
            filtered["ref_part"][0, ref_local_idx] = True
        else:
            filtered["ref_part"][0, 0] = True

        return filtered

    def _run_flow_matching(self, data_dict):
        """
        Run the existing GARF flow-matching solver on the filtered batch.

        The initial noisy pose is initialized from the MCTS first-pose
        estimates instead of pure random noise.
        """
        with torch.no_grad():
            points_per_part = data_dict["points_per_part"]
            part_valids = points_per_part != 0

            if not part_valids.any():
                return None

            part_scale = data_dict["scale"][part_valids]
            ref_part = data_dict["ref_part"][part_valids]

            gt_trans = data_dict["translations"][part_valids]
            gt_rots = data_dict["quaternions"][part_valids]
            gt_trans_and_rots = torch.cat([gt_trans, gt_rots], dim=-1)

            initial_poses = data_dict.get("initial_poses", None)

            if initial_poses is not None:
                noisy_trans_and_rots = initial_poses[part_valids].clone()
            else:
                noisy_trans_and_rots = torch.randn_like(gt_trans_and_rots)

            # Add a small amount of noise to non-reference initial poses.
            if (~ref_part).any() and self.flow_init_noise > 0:
                noisy_trans_and_rots[~ref_part] += (
                    torch.randn_like(noisy_trans_and_rots[~ref_part])
                    * self.flow_init_noise
                )

                # Renormalize quaternions.
                quat = noisy_trans_and_rots[~ref_part, 3:]
                quat = quat / (quat.norm(dim=-1, keepdim=True) + 1e-8)
                noisy_trans_and_rots[~ref_part, 3:] = quat

            # Reference fragment stays anchored.
            noisy_trans_and_rots[ref_part] = gt_trans_and_rots[ref_part]

            latent = self.garf_model._extract_features(data_dict)

            scheduler = self.garf_model.val_noise_scheduler
            scheduler.set_timesteps(
                num_inference_steps=self.garf_model.inference_config.get(
                    "num_inference_steps",
                    20,
                )
            )

            for t in scheduler.timesteps:
                timesteps = (
                    t.reshape(-1)
                    .repeat(len(noisy_trans_and_rots))
                    .to(noisy_trans_and_rots.device)
                )

                denoiser_out = self.garf_model.denoiser(
                    x=noisy_trans_and_rots,
                    timesteps=timesteps,
                    latent=latent,
                    part_valids=part_valids,
                    scale=part_scale,
                    ref_part=ref_part,
                )

                noisy_trans_and_rots = scheduler.step(
                    denoiser_out["pred"],
                    t,
                    noisy_trans_and_rots,
                ).prev_sample

                noisy_trans_and_rots[ref_part] = gt_trans_and_rots[ref_part]

            return noisy_trans_and_rots

    def test_step(self, batch, batch_idx):
        self._enable_mc_dropout()

        with torch.no_grad():
            feats = self.extract_feats(batch)

        pts_per_part = batch["points_per_part"]
        ref_part = batch["ref_part"]
        gt_trans = batch["translations"]
        gt_quats = batch["quaternions"]

        B, P = pts_per_part.shape

        for b in range(B):
            valid_indices = torch.where(pts_per_part[b] > 0)[0]

            if len(valid_indices) == 0:
                continue

            ref_idx = ref_part[b].item()
            sample_idx = self.sample_counter
            self.sample_counter += 1

            ref_feat = feats[b, ref_idx]

            initial_state = AssemblyState(
                asm_feat=ref_feat,
                member_feats=ref_feat.unsqueeze(0),
                asm_indices=[ref_idx],
                score=0.0,
                poses={ref_idx: np.zeros(7, dtype=np.float32)},
            )

            beam = [initial_state]

            # ------------------------------------------------------------
            # MCTS / beam search
            # ------------------------------------------------------------
            for step in range(self.max_depth):
                next_beam = []

                for beam_id, state in enumerate(beam):
                    unselected = [
                        int(i.item())
                        for i in valid_indices
                        if int(i.item()) not in state.asm_indices
                    ]

                    if len(unselected) == 0:
                        continue

                    # ----------------------------------------------------
                    # 1. ANNCUR compatibility scoring.
                    #    This is the main cross-encoder filter.
                    # ----------------------------------------------------
                    anncur_scores = {}

                    for c_idx in unselected:
                        c_feat = feats[b, c_idx]

                        with torch.no_grad():
                            anncur_prob = self._anncur_state_score(state, c_feat)

                        anncur_scores[c_idx] = float(anncur_prob.item())

                    # ----------------------------------------------------
                    # 2. Optional pruning using ANNCUR.
                    # ----------------------------------------------------
                    if (
                        self.anncur_candidate_top_k > 0
                        and len(unselected) > self.anncur_candidate_top_k
                    ):
                        ranked = sorted(
                            anncur_scores.items(),
                            key=lambda x: x[1],
                            reverse=True,
                        )
                        selected_candidates = [
                            idx for idx, _ in ranked[: self.anncur_candidate_top_k]
                        ]
                    else:
                        selected_candidates = unselected

                    candidate_tree_scores = {}
                    candidate_combined_scores = {}
                    candidate_poses = {}

                    # ----------------------------------------------------
                    # 3. First-pose estimation for ANNCUR-selected candidates.
                    # ----------------------------------------------------
                    for c_idx in selected_candidates:
                        c_feat = feats[b, c_idx]

                        with torch.no_grad():
                            pred_pose, tree_prob = self.scorer(
                                state.asm_feat,
                                c_feat,
                                add_noise=self.feature_noise_std > 0,
                                noise_std=self.feature_noise_std,
                            )

                        anncur_prob = anncur_scores[c_idx]
                        combined_prob = self._fuse_scores(anncur_prob, tree_prob.item())

                        candidate_tree_scores[c_idx] = float(tree_prob.item())
                        candidate_combined_scores[c_idx] = float(combined_prob)
                        candidate_poses[c_idx] = pred_pose[0].detach().cpu().numpy()

                        new_member_feats = torch.cat(
                            [state.member_feats, c_feat.unsqueeze(0)],
                            dim=0,
                        )

                        new_asm_feat = new_member_feats.mean(dim=0)

                        new_poses = state.poses.copy()
                        new_poses[c_idx] = candidate_poses[c_idx]

                        new_score = state.score + np.log(float(combined_prob) + 1e-8)

                        next_beam.append(
                            AssemblyState(
                                asm_feat=new_asm_feat,
                                member_feats=new_member_feats,
                                asm_indices=state.asm_indices + [c_idx],
                                score=float(new_score),
                                poses=new_poses,
                            )
                        )

                    # ----------------------------------------------------
                    # 4. Trace this expansion.
                    # ----------------------------------------------------
                    best_combined = (
                        max(candidate_combined_scores.values())
                        if len(candidate_combined_scores) > 0
                        else 0.0
                    )

                    self.tracer.record_mcts_step(
                        sample_idx=sample_idx,
                        step=step,
                        beam_id=beam_id,
                        selected_fragments=state.asm_indices,
                        candidate_scores=candidate_combined_scores,
                        candidate_poses=candidate_poses,
                        cumulative_score=state.score,
                        match_prob=best_combined,
                        candidate_anncur_scores=anncur_scores,
                        candidate_tree_scores=candidate_tree_scores,
                        candidate_combined_scores=candidate_combined_scores,
                        search_backend="anncur+tree",
                    )

                if len(next_beam) == 0:
                    break

                next_beam.sort(key=lambda x: x.score, reverse=True)
                beam = next_beam[: self.beam_width]

            # ------------------------------------------------------------
            # Consensus voting across beam paths.
            # ------------------------------------------------------------
            frag_counts = Counter()
            beam_paths = []
            beam_scores = []

            for state in beam:
                beam_paths.append(state.asm_indices)
                beam_scores.append(state.score)

                for fid in state.asm_indices:
                    frag_counts[fid] += 1

            threshold = max(1, len(beam) // 2)

            consensus_frags = [
                fid for fid, count in frag_counts.items() if count >= threshold
            ]

            if len(consensus_frags) == 0:
                consensus_frags = [ref_idx]

            # Average first-pose estimates across beam states for consensus fragments.
            consensus_poses = {}

            for fid in consensus_frags:
                fid_poses = []

                for state in beam:
                    if fid in state.poses:
                        fid_poses.append(state.poses[fid])

                if len(fid_poses) > 0:
                    consensus_poses[fid] = np.mean(fid_poses, axis=0)
                else:
                    consensus_poses[fid] = np.zeros(7, dtype=np.float32)

            self.tracer.record_mcts_consensus(
                sample_idx=sample_idx,
                beam_paths=beam_paths,
                beam_scores=beam_scores,
                frag_vote_counts=dict(frag_counts),
                consensus_threshold=threshold,
                consensus_fragments=consensus_frags,
                consensus_poses=consensus_poses,
            )

            # ------------------------------------------------------------
            # Run flow matching on consensus fragments.
            # ------------------------------------------------------------
            ordered_frags = [ref_idx] + [
                fid for fid in consensus_frags if fid != ref_idx
            ]

            keep_indices = torch.tensor(
                ordered_frags,
                device=pts_per_part.device,
                dtype=torch.long,
            )

            filtered_batch = self._filter_batch(
                batch,
                b,
                keep_indices,
                pts_per_part,
                ref_idx,
            )

            initial_pose_tensor = torch.zeros(
                1,
                len(ordered_frags),
                7,
                device=pts_per_part.device,
                dtype=torch.float32,
            )

            for local_idx, global_idx in enumerate(ordered_frags):
                if global_idx == ref_idx:
                    initial_pose_tensor[0, local_idx, :3] = gt_trans[b, global_idx]
                    initial_pose_tensor[0, local_idx, 3:] = gt_quats[b, global_idx]
                else:
                    initial_pose_tensor[0, local_idx] = torch.tensor(
                        consensus_poses.get(global_idx, np.zeros(7, dtype=np.float32)),
                        device=pts_per_part.device,
                        dtype=torch.float32,
                    )

            filtered_batch["initial_poses"] = initial_pose_tensor

            final_trans_rots = self._run_flow_matching(filtered_batch)

            # ------------------------------------------------------------
            # Record final poses.
            # ------------------------------------------------------------
            gt_poses_dict = {}
            final_poses_dict = {}

            for local_idx, global_idx in enumerate(ordered_frags):
                gt_t = gt_trans[b, global_idx].detach().cpu().numpy()
                gt_q = gt_quats[b, global_idx].detach().cpu().numpy()

                gt_poses_dict[global_idx] = np.concatenate([gt_t, gt_q])

                if final_trans_rots is not None and local_idx < final_trans_rots.shape[0]:
                    final_poses_dict[global_idx] = (
                        final_trans_rots[local_idx].detach().cpu().numpy()
                    )
                else:
                    final_poses_dict[global_idx] = consensus_poses.get(
                        global_idx,
                        np.zeros(7, dtype=np.float32),
                    )

            self.tracer.record_flow_matching_result(
                sample_idx=sample_idx,
                fragment_ids=ordered_frags,
                initial_poses=consensus_poses,
                final_poses=final_poses_dict,
                gt_poses=gt_poses_dict,
            )

    def on_test_epoch_end(self):
        self.tracer.save("mcts_traces.json")


@hydra.main(version_base="1.3", config_path="./configs", config_name="eval")
def main(cfg: DictConfig):
    garf_model = hydra.utils.instantiate(cfg.model)

    if cfg.get("ckpt_path"):
        ckpt = torch.load(cfg.ckpt_path, map_location="cpu")
        garf_model.load_state_dict(ckpt["state_dict"], strict=False)

    model = MCTSEvaluator(
        garf_model=garf_model,
        mcts_ckpt=cfg.search_ckpt,
        anncur_ckpt=cfg.anncur_ckpt,
        beam_width=cfg.beam_width,
        max_depth=cfg.max_depth,
        anncur_weight=cfg.anncur_weight,
        score_fusion=cfg.score_fusion,
        anncur_aggregation=cfg.anncur_aggregation,
        anncur_candidate_top_k=cfg.anncur_candidate_top_k,
        mc_dropout=cfg.mc_dropout,
        feature_noise_std=cfg.feature_noise_std,
        flow_init_noise=cfg.flow_init_noise,
        save_dir=cfg.trace_save_dir,
    )

    datamodule = hydra.utils.instantiate(cfg.data)

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
    )

    trainer.test(model, datamodule)


if __name__ == "__main__":
    main()