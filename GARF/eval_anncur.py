import hydra
from omegaconf import DictConfig
import torch
import pytorch_lightning as pl
import numpy as np
from assembly.models.search.scorers import ANNCURCrossEncoder, pool_part_features
from assembly.models.search.tracer import SearchTracer


class ANNCUREvaluator(pl.LightningModule):
    def __init__(self, garf_model, anncur_ckpt, top_k=5, save_dir="traces"):
        super().__init__()
        self.garf_model = garf_model
        self.top_k = top_k

        self.anncur = ANNCURCrossEncoder(feat_dim=garf_model.feature_extractor.pc_feat_dim)
        ckpt = torch.load(anncur_ckpt, map_location="cpu")
        self.anncur.load_state_dict(ckpt["state_dict"]["scorer"])
        self.anncur.eval()

        self.tracer = SearchTracer(save_dir, "anncur")
        self.sample_counter = 0

    def extract_feats(self, data_dict):
        out = self.garf_model.feature_extractor(data_dict)
        return pool_part_features(out["point"]["feat"], data_dict["points_per_part"])

    def test_step(self, batch, batch_idx):
        feats = self.extract_feats(batch)
        pts_per_part = batch["points_per_part"]
        ref_part = batch["ref_part"]
        gt_trans = batch["translations"]
        gt_quats = batch["quaternions"]

        B, P = pts_per_part.shape

        for b in range(B):
            valid_indices = torch.where(pts_per_part[b] > 0)[0]
            ref_idx = ref_part[b].item()
            sample_idx = self.sample_counter
            self.sample_counter += 1

            q_feat = feats[b, ref_idx].unsqueeze(0)
            c_feats = feats[b, valid_indices]

            with torch.no_grad():
                scores = self.anncur(q_feat, c_feats)

            # Record all scores
            all_scores = {}
            for i, vidx in enumerate(valid_indices):
                all_scores[vidx.item()] = torch.sigmoid(scores[i]).item()

            # Select Top-K
            non_ref_mask = valid_indices != ref_idx
            non_ref_indices = valid_indices[non_ref_mask]
            non_ref_scores = scores[non_ref_mask]

            k = min(self.top_k, len(non_ref_indices))
            top_k_scores, top_k_local = torch.topk(torch.sigmoid(non_ref_scores), k)
            top_k_global = non_ref_indices[top_k_local].tolist()

            self.tracer.record_anncur_search(
                sample_idx=sample_idx,
                query_fragment=ref_idx,
                all_scores=all_scores,
                selected_top_k=top_k_global,
                top_k_scores=top_k_scores.cpu().tolist(),
            )

            # Filter and run flow matching
            keep_indices = torch.tensor([ref_idx] + top_k_global, device=self.device)
            filtered_batch = self._filter_batch(batch, b, keep_indices, pts_per_part, ref_idx)

            fm_output = self.garf_model(filtered_batch)

            # Record results
            gt_poses_dict = {}
            final_poses = {}
            for i, frag_idx in enumerate(keep_indices.tolist()):
                gt_t = gt_trans[b, frag_idx].cpu().numpy()
                gt_q = gt_quats[b, frag_idx].cpu().numpy()
                gt_poses_dict[frag_idx] = np.concatenate([gt_t, gt_q])
                final_poses[frag_idx] = np.zeros(7)  # Will be filled from fm_output

            self.tracer.record_flow_matching_result(
                sample_idx=sample_idx,
                fragment_ids=keep_indices.tolist(),
                initial_poses={fid: np.zeros(7) for fid in keep_indices.tolist()},
                final_poses=final_poses,
                gt_poses=gt_poses_dict,
            )

    def _filter_batch(self, batch, b, keep_indices, pts_per_part, ref_idx):
        P = pts_per_part.shape[1]
        filtered = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor) and v.dim() > 1 and v.shape[1] == P:
                filtered[k] = v[b:b+1, keep_indices]
            elif isinstance(v, torch.Tensor) and v.dim() == 1 and v.shape[0] == batch["points_per_part"].shape[0]:
                filtered[k] = v[b:b+1]
            else:
                filtered[k] = v
        filtered["points_per_part"] = pts_per_part[b:b+1, keep_indices]
        filtered["ref_part"] = torch.zeros(1, len(keep_indices), dtype=torch.bool, device=self.device)
        filtered["ref_part"][0, 0] = True
        return filtered

    def on_test_epoch_end(self):
        self.tracer.save("anncur_traces.json")


@hydra.main(version_base="1.3", config_path="./configs", config_name="eval")
def main(cfg: DictConfig):
    garf_model = hydra.utils.instantiate(cfg.model)
    if cfg.get("ckpt_path"):
        ckpt = torch.load(cfg.ckpt_path, map_location="cpu")
        garf_model.load_state_dict(ckpt["state_dict"], strict=False)

    save_dir = cfg.get("trace_save_dir", "traces")
    model = ANNCUREvaluator(garf_model, cfg.search_ckpt, cfg.search_top_k, save_dir=save_dir)

    datamodule = hydra.utils.instantiate(cfg.data)
    trainer = pl.Trainer(accelerator="gpu", devices=1)
    trainer.test(model, datamodule)


if __name__ == "__main__":
    main()