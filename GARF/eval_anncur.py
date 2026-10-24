import hydra
from omegaconf import DictConfig
import torch
import numpy as np
import pytorch_lightning as pl
from assembly.models.search.scorers import (
    ANNCURCrossEncoder,
    load_search_module,
    pool_part_features,
)
from assembly.models.search.tracer import SearchTracer


class ANNCUREvaluator(pl.LightningModule):
    def __init__(self, garf_model, anncur_ckpt, top_k=5, save_dir="traces"):
        super().__init__()
        self.garf_model = garf_model
        self.garf_model.eval()
        self.top_k = top_k

        feat_dim = garf_model.feature_extractor.pc_feat_dim
        self.anncur = load_search_module(
            ANNCURCrossEncoder, anncur_ckpt, feat_dim=feat_dim
        )
        self.anncur.eval()

        self.tracer = SearchTracer(save_dir, "anncur")
        self.sample_counter = 0

    def extract_feats(self, data_dict):
        with torch.no_grad():
            out = self.garf_model.feature_extractor(data_dict)
        return pool_part_features(out["point"]["feat"], data_dict["points_per_part"])

    def test_step(self, batch, batch_idx):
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

            q_feat = feats[b, ref_idx].unsqueeze(0)
            c_feats = feats[b, valid_indices]

            with torch.no_grad():
                scores = self.anncur(
                    q_feat.expand(len(valid_indices), -1), c_feats
                )

            # Record all scores
            all_scores = {}
            for i, vidx in enumerate(valid_indices):
                all_scores[vidx.item()] = torch.sigmoid(scores[i]).item()

            # Select Top-K
            non_ref_mask = valid_indices != ref_idx
            non_ref_indices = valid_indices[non_ref_mask]
            non_ref_scores = torch.sigmoid(scores[non_ref_mask])

            k = min(self.top_k, len(non_ref_indices))
            top_k_scores, top_k_local = torch.topk(non_ref_scores, k)
            top_k_global = non_ref_indices[top_k_local].tolist()

            self.tracer.record_anncur_search(
                sample_idx=sample_idx,
                query_fragment=ref_idx,
                all_scores=all_scores,
                selected_top_k=top_k_global,
                top_k_scores=top_k_scores.cpu().tolist(),
            )

    def on_test_epoch_end(self):
        self.tracer.save("anncur_traces.json")


@hydra.main(version_base="1.3", config_path="./configs", config_name="eval")
def main(cfg: DictConfig):
    garf_model = hydra.utils.instantiate(cfg.model)

    if cfg.get("ckpt_path"):
        ckpt = torch.load(cfg.ckpt_path, map_location="cpu")
        garf_model.load_state_dict(ckpt["state_dict"], strict=False)

    model = ANNCUREvaluator(
        garf_model,
        cfg.search_ckpt,
        cfg.search_top_k,
        save_dir=cfg.trace_save_dir,
    )

    # Instantiate Jomon pottery datamodule
    datamodule = hydra.utils.instantiate(cfg.data)

    trainer = pl.Trainer(accelerator="gpu", devices=1)
    trainer.test(model, datamodule)


if __name__ == "__main__":
    main()