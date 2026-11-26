"""
Model 1 -- one-shot cross-encoder, the expensive f_theta(q,i) of annCUR/adaCUR.

Jointly encodes a fragment pair: a Transformer over
[CLS ; query point tokens (type 0) ; item point tokens (type 1)].
Attention runs over 1 + 2K real tokens, so the query genuinely conditions the
item representation.

Output: a scalar compatibility logit.  This is the score that
cur.py approximates under a budget of exact CE calls.

DualEncoder: cheap dot product on mean-pooled descriptors.  Roles are exactly
the paper's DE baselines: adaCUR first-round init (adaCUR_DEBASE), the
retrieve-and-rerank baseline, and nothing else.  Trained with adjacency BCE
plus distillation toward CE logits (the DE_base^ce analogue).
"""
import math
import torch
import torch.nn as nn


class PairTrunk(nn.Module):
    """Shared joint encoder over two point-token sets."""
    def __init__(self, feat_dim=64, d_model=128, n_layers=2, n_heads=4,
                 dropout=0.1, num_tokens=128):
        super().__init__()
        self.num_tokens = num_tokens
        self.d_model = d_model
        self.token_proj = nn.Linear(feat_dim, d_model)
        self.coord_mlp = nn.Sequential(
            nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.type_emb = nn.Embedding(2, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=2 * d_model,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, xyz_q, tok_q, xyz_i, tok_i):
        B = tok_q.shape[0]
        q = self.token_proj(tok_q) + self.coord_mlp(xyz_q) + self.type_emb.weight[0]
        i = self.token_proj(tok_i) + self.coord_mlp(xyz_i) + self.type_emb.weight[1]
        seq = torch.cat([self.cls.expand(B, -1, -1), q, i], dim=1)
        return self.encoder(seq)[:, 0]


class FragmentCrossEncoder(nn.Module):
    def __init__(self, feat_dim=64, d_model=128, n_layers=2, n_heads=4,
                 dropout=0.1, num_tokens=128):
        super().__init__()
        self.num_tokens = num_tokens
        self.trunk = PairTrunk(feat_dim, d_model, n_layers, n_heads, dropout, num_tokens)
        self.match_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, 1))

    def forward(self, xyz_q, tok_q, xyz_i, tok_i):
        """-> (B,) compatibility logits."""
        return self.match_head(self.trunk(xyz_q, tok_q, xyz_i, tok_i)).squeeze(-1)

    @torch.no_grad()
    def prob(self, xyz_q, tok_q, xyz_i, tok_i):
        return torch.sigmoid(self.forward(xyz_q, tok_q, xyz_i, tok_i))


class DualEncoder(nn.Module):
    """Cheap late-interaction dot product. Initializer / baseline only."""
    def __init__(self, feat_dim=64):
        super().__init__()
        self.q_proj = nn.Linear(feat_dim, feat_dim)
        self.i_proj = nn.Linear(feat_dim, feat_dim)
        self.log_scale = nn.Parameter(torch.zeros(1))

    def forward(self, q_pool, i_pool):
        q, i = self.q_proj(q_pool), self.i_proj(i_pool)
        return (q * i).sum(-1) / math.sqrt(q.shape[-1]) * self.log_scale.exp()