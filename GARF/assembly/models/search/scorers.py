import torch
import torch.nn as nn


def scatter_mean(src, index, dim_size):
    """
    Pure PyTorch fallback for torch_scatter.scatter_mean.
    """
    out = torch.zeros(dim_size, src.shape[-1], device=src.device, dtype=src.dtype)
    count = torch.zeros(dim_size, 1, device=src.device, dtype=src.dtype)

    out.scatter_add_(0, index.unsqueeze(-1).expand_as(src), src)
    count.scatter_add_(0, index.unsqueeze(-1), torch.ones_like(src[:, :1]))

    return out / count.clamp(min=1)


def pool_part_features(feat_flat, points_per_part):
    """
    Pools sparse point features back to (B, P, C) using points_per_part.

    Args:
        feat_flat: (N_valid_sum, C)
        points_per_part: (B, P)

    Returns:
        pooled_feats: (B, P, C)
    """
    B, P = points_per_part.shape
    part_indices = torch.arange(B * P, device=feat_flat.device).repeat_interleave(
        points_per_part.reshape(-1)
    )

    pooled_flat = scatter_mean(feat_flat, part_indices, B * P)
    return pooled_flat.view(B, P, -1)


class ANNCURCrossEncoder(nn.Module):
    """
    ANNCUR cross-encoder.

    This is used as the compatibility discriminator.
    It can score:
        - reference fragment vs candidate fragment
        - assembled fragment vs candidate fragment
        - each member of an assembly vs candidate fragment
    """

    def __init__(self, feat_dim=64, num_heads=8, dropout=0.3):
        super().__init__()

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=feat_dim,
            num_heads=num_heads,
            batch_first=True,
        )

        self.match_head = nn.Sequential(
            nn.Linear(feat_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, q_feat, c_feat):
        """
        Args:
            q_feat: (B, C) query / assembly-member features
            c_feat: (B, C) candidate features

        Returns:
            logits: (B,)
        """
        if q_feat.dim() == 1:
            q_feat = q_feat.unsqueeze(0)
        if c_feat.dim() == 1:
            c_feat = c_feat.unsqueeze(0)

        # Cross-attention over global descriptors.
        # Shape: (B, 1, C)
        attn_out, _ = self.cross_attention(
            q_feat.unsqueeze(1),
            c_feat.unsqueeze(1),
            c_feat.unsqueeze(1),
        )

        combined = torch.cat([q_feat, attn_out.squeeze(1)], dim=-1)
        logits = self.match_head(combined).squeeze(-1)

        return logits

    def predict_prob(self, q_feat, c_feat):
        return torch.sigmoid(self.forward(q_feat, c_feat))


class TreeSearchScorer(nn.Module):
    """
    Tree-search first-pose estimator.

    This module is used by MCTS to predict the candidate's first pose
    relative to the current assembled state.
    """

    def __init__(self, feat_dim=64, dropout=0.3):
        super().__init__()

        self.pose_head = nn.Sequential(
            nn.Linear(feat_dim * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 7),
        )

        self.match_head = nn.Sequential(
            nn.Linear(feat_dim * 2 + 7, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def _combine(self, asm_feat, cand_feat, add_noise=False, noise_std=0.02):
        if asm_feat.dim() == 1:
            asm_feat = asm_feat.unsqueeze(0)
        if cand_feat.dim() == 1:
            cand_feat = cand_feat.unsqueeze(0)

        combined = torch.cat([asm_feat, cand_feat], dim=-1)

        if add_noise and noise_std > 0:
            combined = combined + torch.randn_like(combined) * noise_std

        return combined

    def _normalize_pose(self, pose):
        trans = pose[:, :3]
        quat = pose[:, 3:]

        quat = quat / (quat.norm(dim=-1, keepdim=True) + 1e-8)

        return torch.cat([trans, quat], dim=-1)

    def forward_pose(self, asm_feat, cand_feat, add_noise=False, noise_std=0.02):
        combined = self._combine(
            asm_feat,
            cand_feat,
            add_noise=add_noise,
            noise_std=noise_std,
        )

        pose = self.pose_head(combined)
        return self._normalize_pose(pose)

    def forward(self, asm_feat, cand_feat, add_noise=False, noise_std=0.02):
        """
        Returns:
            pred_pose: (B, 7)
            match_prob: (B,)
        """
        combined = self._combine(
            asm_feat,
            cand_feat,
            add_noise=add_noise,
            noise_std=noise_std,
        )

        pred_pose = self.pose_head(combined)
        pred_pose = self._normalize_pose(pred_pose)

        match_input = torch.cat([combined, pred_pose], dim=-1)
        match_prob = self.match_head(match_input).squeeze(-1)

        return pred_pose, match_prob


def load_search_module(module_cls, ckpt_path, feat_dim=64, prefix="scorer.", **kwargs):
    """
    Robust loader for search heads trained by train_search.py.

    Handles:
        - raw state_dict checkpoints
        - PyTorch Lightning checkpoints
        - checkpoints where the head is stored under prefix "scorer."
    """
    model = module_cls(feat_dim=feat_dim, **kwargs)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)

    # Strip Lightning prefix if present.
    stripped = {}
    for k, v in state.items():
        if k.startswith(prefix):
            stripped[k[len(prefix):]] = v

    if len(stripped) > 0:
        state = stripped

    missing, unexpected = model.load_state_dict(state, strict=False)

    if len(missing) > 0:
        print(f"[load_search_module] Missing keys for {module_cls.__name__}: {missing}")

    if len(unexpected) > 0:
        print(f"[load_search_module] Unexpected keys for {module_cls.__name__}: {unexpected}")

    return model