import hydra
from omegaconf import DictConfig
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
import random
import pytorch3d.transforms as transforms
from assembly.models.search.scorers import ANNCURCrossEncoder, TreeSearchScorer, pool_part_features

class SearchLightningModule(pl.LightningModule):
    def __init__(self, feature_extractor, search_model_type="anncur", lr=1e-4):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.lr = lr
        
        # Freeze backbone
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
            
        if search_model_type == "anncur":
            self.scorer = ANNCURCrossEncoder(feat_dim=feature_extractor.pc_feat_dim)
        else:
            self.scorer = TreeSearchScorer(feat_dim=feature_extractor.pc_feat_dim)
            
        self.model_type = search_model_type

    def extract_feats(self, data_dict):
        out = self.feature_extractor(data_dict)
        return pool_part_features(out["point"]["feat"], data_dict["points_per_part"])

    def training_step(self, batch, batch_idx):
        pcds = batch["pointclouds"] # (B, P, N, 3)
        pts_per_part = batch["points_per_part"] # (B, P)
        gt_trans = batch["translations"] # (B, P, 3)
        gt_quats = batch["quaternions"] # (B, P, 4)
        
        B, P = pts_per_part.shape
        
        with torch.no_grad():
            feats = self.extract_feats(batch) # (B, P, C)
            
        loss = 0
        for b in range(B):
            valid_indices = torch.where(pts_per_part[b] > 0)[0]
            if len(valid_indices) < 2: continue
            
            # Positive pair
            q_idx, p_idx = random.sample(valid_indices.tolist(), 2)
            q_feat = feats[b, q_idx]
            p_feat = feats[b, p_idx]
            
            if self.model_type == "anncur":
                pos_score = self.scorer(q_feat.unsqueeze(0), p_feat.unsqueeze(0))
                pos_loss = F.binary_cross_entropy_with_logits(pos_score, torch.ones(1, device=self.device))
                
                # Negative pair (random fragment from another object in batch if possible, else just noise)
                n_idx = random.choice(valid_indices.tolist())
                n_feat = feats[b, n_idx] + torch.randn_like(feats[b, n_idx]) * 0.5 # Synthetic negative for simplicity
                neg_score = self.scorer(q_feat.unsqueeze(0), n_feat.unsqueeze(0))
                neg_loss = F.binary_cross_entropy_with_logits(neg_score, torch.zeros(1, device=self.device))
                
                loss += pos_loss + neg_loss
                
            else: # MCTS
                # Create assembled state (transform p_idx to global frame using GT)
                trans, quat = gt_trans[b, q_idx], gt_quats[b, q_idx]
                # For MCTS, we simulate the assembled state as the query feature
                asm_feat = q_feat 
                
                pred_pose, match_prob = self.scorer(asm_feat.unsqueeze(0), p_feat.unsqueeze(0))
                
                # Pose Loss
                gt_pose = torch.cat([gt_trans[b, p_idx], gt_quats[b, p_idx]], dim=-1)
                pose_loss = F.mse_loss(pred_pose[0, :3], gt_pose[:3])
                q1, q2 = pred_pose[0, 3:], gt_pose[3:]
                quat_loss = torch.min(F.mse_loss(q1, q2), F.mse_loss(q1, -q2))
                
                # Match Loss
                match_loss = F.binary_cross_entropy(match_prob, torch.ones(1, device=self.device))
                
                loss += pose_loss + quat_loss + match_loss

        self.log("train_loss", loss / B, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.scorer.parameters(), lr=self.lr)

@hydra.main(version_base="1.3", config_path="./configs", config_name="train")
def main(cfg: DictConfig):
    # Load base GARF model to get the feature extractor
    base_model = hydra.utils.instantiate(cfg.model)
    if cfg.get("ckpt_path"):
        ckpt = torch.load(cfg.ckpt_path, map_location="cpu")
        base_model.load_state_dict(ckpt["state_dict"], strict=False)
        
    feature_extractor = base_model.feature_extractor
    
    search_type = cfg.get("search_type", "anncur")
    model = SearchLightningModule(feature_extractor, search_type=search_type)
    
    datamodule = hydra.utils.instantiate(cfg.data)
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=f"search_checkpoints/{search_type}",
        filename="best",
        monitor="train_loss",
        mode="min"
    )
    
    trainer = pl.Trainer(
        max_epochs=20,
        accelerator="gpu",
        devices=1,
        callbacks=[checkpoint_callback],
        log_every_n_steps=50
    )
    
    trainer.fit(model, datamodule)

if __name__ == "__main__":
    main()