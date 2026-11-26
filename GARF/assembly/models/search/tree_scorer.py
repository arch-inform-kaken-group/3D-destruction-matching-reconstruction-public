"""
Models 2 & 3 -- TreeSearchScorer.  Identical architecture, SEPARATE weights.

Joint encoding of (partial assembly tokens, candidate tokens) yields:
  match logit : does this candidate belong next to this assembly
  pose        : 7-DoF world-frame pose, quaternion normalised
  critic      : pose-CONDITIONED placement validity in [0,1]

STOP is scored by the SAME trunk against a learned null-candidate token set.
Because the null item carries no geometry, the resulting CLS encodes the
assembly alone, and stop_head reads "is this assembly complete?".  Putting
STOP through the same joint encoder means its logit is directly comparable
to the match logits, so a single softmax gives priors over
{candidate_1 ... candidate_n, STOP}.  The tree learns when to stop instead
of being cut off at a fixed depth.
"""
import torch
import torch.nn as nn

from .common import normalize_quat
from .cross_encoder import PairTrunk


class TreeSearchScorer(nn.Module):
    def __init__(self, feat_dim=64, d_model=128, n_layers=2, n_heads=4,
                 dropout=0.1, num_tokens=128):
        super().__init__()
        self.num_tokens = num_tokens
        self.feat_dim = feat_dim
        self.trunk = PairTrunk(feat_dim, d_model, n_layers, n_heads, dropout, num_tokens)
        self.match_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, 1))
        self.pose_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 7))
        self.critic_head = nn.Sequential(
            nn.Linear(d_model + 7, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, 1), nn.Sigmoid())
        # Learned null fragment. Small random init breaks token symmetry.
        self.stop_feat = nn.Parameter(torch.randn(1, 1, feat_dim) * 0.02)
        self.stop_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    def encode(self, xyz_q, tok_q, xyz_i, tok_i):
        return self.trunk(xyz_q, tok_q, xyz_i, tok_i)

    def logit(self, cls):
        return self.match_head(cls).squeeze(-1)

    def pose(self, cls):
        return normalize_quat(self.pose_head(cls))

    def critic(self, cls, pose):
        return self.critic_head(torch.cat([cls, pose], dim=-1)).squeeze(-1)

    def stop_logit(self, xyz_a, tok_a):
        """
        Completeness logit of an assembly. (B,K,3),(B,K,C) -> (B,).
        The null candidate has zero coordinates and identical tokens, so no
        item-side information enters; the decision is driven by the assembly.
        """
        B, K, _ = tok_a.shape
        null_tok = self.stop_feat.expand(B, K, self.feat_dim)
        null_xyz = torch.zeros(B, K, 3, device=tok_a.device, dtype=tok_a.dtype)
        return self.stop_head(self.trunk(xyz_a, tok_a, null_xyz, null_tok)).squeeze(-1)

    def stop_prob(self, xyz_a, tok_a):
        return torch.sigmoid(self.stop_logit(xyz_a, tok_a))

    def forward(self, xyz_q, tok_q, xyz_i, tok_i):
        cls = self.encode(xyz_q, tok_q, xyz_i, tok_i)
        return self.logit(cls), self.pose(cls), cls