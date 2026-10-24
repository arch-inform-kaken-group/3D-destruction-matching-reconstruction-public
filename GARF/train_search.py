import hydra
from omegaconf import DictConfig
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader
import random
from tqdm import tqdm

from assembly.models.search.scorers import (
    ANNCURCrossEncoder,
    TreeSearchScorer,
    pool_part_features,
)


class SearchLightningModule(pl.LightningModule):
    def __init__(self, feature_extractor, search_model_type="anncur", lr=1e-4, cache_batch_size=8):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.lr = lr
        self.cache_batch_size = cache_batch_size
        self.epoch_cache = []

        # Freeze the PTv3 backbone
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

        feat_dim = feature_extractor.pc_feat_dim
        if search_model_type == "anncur":
            self.scorer = ANNCURCrossEncoder(feat_dim=feat_dim)
        else:
            self.scorer = TreeSearchScorer(feat_dim=feat_dim)

        self.model_type = search_model_type

    def extract_feats(self, data_dict):
        with torch.no_grad():
            out = self.feature_extractor(data_dict)
        return pool_part_features(out["point"]["feat"], data_dict["points_per_part"])

    def on_train_epoch_start(self):
        """
        Rebuild embeddings from the Jomon on-the-fly dataset.
        Because JomonDataset uses random seeds for the train split, 
        iterating over it here guarantees fresh fracture variations per epoch.
        """
        print(f"\n[Epoch {self.current_epoch}] Rebuilding embeddings with new fracture variations...")
        self.epoch_cache = []
        self.feature_extractor.eval()
        
        # Create a dedicated extraction loader
        dataset = self.trainer.datamodule.train_dataset
        extract_loader = DataLoader(
            dataset, 
            batch_size=self.cache_batch_size, 
            num_workers=4, 
            shuffle=False,
            collate_fn=dataset.collate_fn,
            persistent_workers=False # Prevent memory leaks during extraction
        )
        
        with torch.no_grad():
            for batch in tqdm(extract_loader, desc="Extracting Features"):
                batch_dev = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                
                feats = self.extract_feats(batch_dev) # (B, P, C)
                pts_per_part = batch_dev["points_per_part"]
                gt_trans = batch_dev["translations"]
                gt_quats = batch_dev["quaternions"]
                
                B, P = pts_per_part.shape
                for b in range(B):
                    valid_indices = torch.where(pts_per_part[b] > 0)[0]
                    for idx in valid_indices:
                        self.epoch_cache.append({
                            "feat": feats[b, idx].detach().cpu(),
                            "gt_pose": torch.cat([gt_trans[b, idx], gt_quats[b, idx]]).detach().cpu(),
                        })
        
        print(f"[Epoch {self.current_epoch}] Cached {len(self.epoch_cache)} fragment embeddings for discriminator training.")

    def training_step(self, batch, batch_idx):
        # Train strictly on the freshly rebuilt epoch cache
        if len(self.epoch_cache) < 4:
            return torch.tensor(0.0, device=self.device, requires_grad=True)
            
        loss = torch.tensor(0.0, device=self.device)
        valid_pairs = 0
        mini_batch_size = 32
        
        # Sample random pairs from the epoch cache
        indices = random.sample(range(len(self.epoch_cache)), min(mini_batch_size * 2, len(self.epoch_cache)))
        
        for i in range(0, len(indices), 2):
            if i + 1 >= len(indices): break
            
            item_q = self.epoch_cache[indices[i]]
            item_p = self.epoch_cache[indices[i+1]]
            
            q_feat = item_q["feat"].to(self.device)
            p_feat = item_p["feat"].to(self.device)
            
            if self.model_type == "anncur":
                pos_score = self.scorer(q_feat.unsqueeze(0), p_feat.unsqueeze(0))
                pos_loss = F.binary_cross_entropy_with_logits(pos_score, torch.ones(1, device=self.device))
                
                # Synthetic negative (noise injection)
                n_feat = p_feat + torch.randn_like(p_feat) * 0.5
                neg_score = self.scorer(q_feat.unsqueeze(0), n_feat.unsqueeze(0))
                neg_loss = F.binary_cross_entropy_with_logits(neg_score, torch.zeros(1, device=self.device))
                
                loss += pos_loss + neg_loss
                valid_pairs += 1
                
            else:  # MCTS tree scorer
                pred_pose, match_prob = self.scorer(
                    q_feat.unsqueeze(0), p_feat.unsqueeze(0), add_noise=True
                )
                gt_pose = item_p["gt_pose"].to(self.device)
                
                pose_loss = F.mse_loss(pred_pose[0, :3], gt_pose[:3])
                q1, q2 = pred_pose[0, 3:], gt_pose[3:]
                quat_loss = torch.min(F.mse_loss(q1, q2), F.mse_loss(q1, -q2))
                match_loss = F.binary_cross_entropy(match_prob, torch.ones(1, device=self.device))
                
                loss += pose_loss + quat_loss + match_loss
                valid_pairs += 1

        if valid_pairs > 0:
            loss = loss / valid_pairs

        self.log("train_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.scorer.parameters(), lr=self.lr)


@hydra.main(version_base="1.3", config_path="./configs", config_name="train")
def main(cfg: DictConfig):
    base_model = hydra.utils.instantiate(cfg.model)

    if cfg.get("ckpt_path"):
        ckpt = torch.load(cfg.ckpt_path, map_location="cpu")
        base_model.load_state_dict(ckpt["state_dict"], strict=False)

    feature_extractor = base_model.feature_extractor
    search_type = cfg.get("search_type", "anncur")
    
    model = SearchLightningModule(
        feature_extractor, 
        search_type=search_type,
        cache_batch_size=cfg.get("cache_batch_size", 8)
    )

    datamodule = hydra.utils.instantiate(cfg.data)

    checkpoint_callback = ModelCheckpoint(
        dirpath=f"search_checkpoints/{search_type}",
        filename="best-epoch_{epoch:02d}",
        monitor="train_loss",
        mode="min",
        save_last=True,
        save_top_k=3,
    )

    trainer = pl.Trainer(
        max_epochs=cfg.trainer.get("max_epochs", 20),
        accelerator="gpu",
        devices=1,
        callbacks=[checkpoint_callback],
        log_every_n_steps=10,
    )

    trainer.fit(model, datamodule)
    print(f"\nSaved {search_type} checkpoint to search_checkpoints/{search_type}/")


if __name__ == "__main__":
    main()