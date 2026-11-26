"""
Shared geometry / feature plumbing, derived from the actual GARF sources.

Pose convention (assembly/data/transform.py):
    rotate_pc returns quat = R.from_matrix(rot_mat.T)  (the INVERSE rotation),
    and the cloud is then divided by scale = max|pc|.  Therefore

        world = quaternion_apply(q, local * scale) + t

    which is exactly what evaluator.calc_*_weighted does.  Every merge in this
    package applies `scale` BEFORE rotation.  Normals are unit vectors: rotate only.

Batch layout (assembly/data/jomon/jomon_dataset.py):
    pointclouds        (B, N_sum, 3)   N_sum == num_points_to_sample (5000)
    points_per_part    (B, P) int64    padded to max_parts (20)
    scale              (B, P, 1)
    translations       (B, P, 3)
    quaternions        (B, P, 4)       w, x, y, z
    graph              (B, P, P) bool  from destruct result["edges"]
    ref_part           (B, P) bool
    num_parts          (B,)   redundancy (B,) == 0

Features: FracSeg.forward runs the encoder under autocast(fp16) and exposes
out["point"]["feat"] BEFORE batch_norm.  We use raw feats everywhere and wrap
re-encoding in the same autocast so train/eval numerics match.
"""
import torch
import pytorch3d.transforms as p3dt


# ----------------------------------------------------------------- geometry
def apply_pose(pts, nrm, trans, quat, scale):
    """local (N,3) -> world. scale is a scalar or 0-dim/1-element tensor."""
    s = torch.as_tensor(scale, device=pts.device, dtype=pts.dtype).reshape(())
    return p3dt.quaternion_apply(quat, pts * s) + trans, p3dt.quaternion_apply(quat, nrm)


def part_slice(batch, b, idx):
    """Return (pts, nrm, scale) of one fragment. Raises on an empty part."""
    ppp = batch["points_per_part"]
    n = int(ppp[b, idx].item())
    if n == 0:
        raise RuntimeError(f"empty fragment {idx} in batch item {b}")
    pc, nm = batch["pointclouds"], batch["pointclouds_normals"]
    if pc.dim() == 4:
        pts, nrm = pc[b, idx, :n], nm[b, idx, :n]
    else:
        ends = torch.cumsum(ppp[b], 0)
        s = int(ends[idx].item()) - n
        pts, nrm = pc[b, s:s + n], nm[b, s:s + n]
    return pts, nrm, batch["scale"][b, idx].reshape(())


def part_feats(feat_flat, ppp, b, idx):
    """Point features of one fragment from the flat FracSeg output."""
    n = int(ppp[b, idx].item())
    off = int(ppp[b, :idx].sum().item())
    base = int(ppp[:b].sum().item())
    return feat_flat[base + off: base + off + n]


def merge_world(parts, ids, poses=None):
    """
    Merge fragments into one world-frame cloud.
    parts: list of dicts with pts/nrm/scale/pose.  poses overrides parts[i]["pose"].
    """
    pl, nl = [], []
    for i in ids:
        p = parts[i]
        pose = p["pose"] if poses is None else poses[i]
        w, wn = apply_pose(p["pts"], p["nrm"], pose[:3], pose[3:], p["scale"])
        pl.append(w); nl.append(wn)
    return torch.cat(pl, 0), torch.cat(nl, 0)


def normalize_quat(pose):
    """(...,7) -> unit quaternion component."""
    q = pose[..., 3:]
    return torch.cat([pose[..., :3], q / (q.norm(dim=-1, keepdim=True) + 1e-8)], dim=-1)


# ----------------------------------------------------------------- features
@torch.no_grad()
def extract_point_feats(frac_seg, batch):
    """Frozen FracSeg forward -> raw flat point features (N_valid_sum, C)."""
    return frac_seg(batch)["point"]["feat"]


@torch.no_grad()
def encode_clouds(frac_seg, pts_list, nrm_list):
    """
    Batched frozen PTv3 pass over arbitrary clouds (merged assemblies, single
    fragments).  Mirrors FracSeg.forward: same input dict, same autocast.
    Errors propagate -- a mean-pool fallback would change the distribution.
    """
    if not pts_list:
        return []
    pts = torch.cat(pts_list, 0)
    nrm = torch.cat(nrm_list, 0)
    counts = torch.tensor([p.shape[0] for p in pts_list], device=pts.device)
    dev_type = "cuda" if pts.is_cuda else "cpu"
    with torch.autocast(device_type=dev_type, dtype=torch.float16, enabled=pts.is_cuda):
        _, point = frac_seg.encoder({
            "coord": pts,
            "offset": torch.cumsum(counts, 0),
            "feat": torch.cat([pts, nrm], dim=-1),
            "grid_size": torch.tensor(frac_seg.grid_size).to(pts.device),
        })
    flat = point["feat"].float()
    out, off = [], 0
    for c in counts.tolist():
        out.append(flat[off:off + c]); off += c
    return out


def sample_tokens(pts, feat, k, generator=None):
    """Fixed-size token set: (k,3) xyz, (k,C) feats. Resamples when N < k."""
    n = pts.shape[0]
    if n >= k:
        sel = torch.randperm(n, generator=generator, device=pts.device)[:k]
    else:
        extra = torch.randint(0, n, (k - n,), generator=generator, device=pts.device)
        sel = torch.cat([torch.arange(n, device=pts.device), extra])
    return pts[sel], feat[sel]


def stack_tokens(tok_list, device):
    return (torch.stack([t[0] for t in tok_list]).to(device),
            torch.stack([t[1] for t in tok_list]).to(device))


def cloud_tokens(frac_seg, pts, nrm, k, seed):
    feat = encode_clouds(frac_seg, [pts], [nrm])[0]
    g = torch.Generator(device=pts.device).manual_seed(int(seed))
    xyz, tok = sample_tokens(pts, feat, k, g)
    return xyz, tok, feat.mean(0)


# ----------------------------------------------------------------- plateau
class PlateauDetector:
    """
    Patience counter for the inner refinement loop (not the tree search).
    Stops when the score fails to beat best-so-far by min_delta for `patience`
    consecutive steps.  Steady improvement smaller than min_delta also stops --
    intentional diminishing-returns behaviour.
    """
    def __init__(self, patience=3, min_delta=0.005):
        self.patience, self.min_delta = patience, min_delta
        self.best_score, self.wait, self.history = -float("inf"), 0, []

    def step(self, score):
        self.history.append(float(score))
        if score > self.best_score + self.min_delta:
            self.best_score, self.wait = float(score), 0
        else:
            self.wait += 1
        return self.wait >= self.patience

    def reset(self):
        self.best_score, self.wait, self.history = -float("inf"), 0, []


# ----------------------------------------------------------------- losses
def pose_losses(pred, gt):
    """(B,7) pairs -> translation MSE, antipodal-symmetric quaternion MSE."""
    if pred.numel() == 0:
        z = torch.zeros((), device=gt.device)
        return z, z
    t = torch.nn.functional.mse_loss(pred[:, :3], gt[:, :3])
    q1, q2 = pred[:, 3:], gt[:, 3:]
    q = torch.min(torch.nn.functional.mse_loss(q1, q2),
                  torch.nn.functional.mse_loss(q1, -q2))
    return t, q


# ----------------------------------------------------------------- loading
def load_head(model, ckpt_path, prefix, expect_type=None, type_key="search_type"):
    """
    Load one search head, failing loudly.  Refuses random / partial init and
    refuses a checkpoint trained for a different search_type (mcts_fp and
    mcts_fmp have IDENTICAL shapes, so shape checks cannot catch a swap).
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = ckpt.get("hyper_parameters", {}) or {}
    if expect_type is not None and hp:
        got = hp.get(type_key)
        if got is not None and got != expect_type:
            raise RuntimeError(
                f"{ckpt_path}: checkpoint was trained for search_type={got!r}, "
                f"but this script needs {expect_type!r}. Retrain or point at the "
                f"right checkpoint.")
    state = ckpt.get("state_dict", ckpt)
    sub = {k[len(prefix) + 1:]: v for k, v in state.items() if k.startswith(prefix + ".")}
    keys = set(model.state_dict())
    matched = keys & set(sub)
    if not matched:
        raise RuntimeError(
            f"{prefix}: no checkpoint keys matched in {ckpt_path} "
            f"(sample keys: {sorted(state)[:6]}). Refusing random weights.")
    bad = [f"{k}: ckpt{tuple(sub[k].shape)} vs model{tuple(model.state_dict()[k].shape)}"
           for k in sorted(matched) if sub[k].shape != model.state_dict()[k].shape]
    if bad:
        raise RuntimeError(f"{prefix}: shape mismatch, retrain the head:\n" + "\n".join(bad))
    res = model.load_state_dict(sub, strict=False)
    if res.missing_keys:
        raise RuntimeError(f"{prefix}: tensors absent from ckpt would stay random: {res.missing_keys}")
    print(f"[load_head] {prefix}: {len(matched)}/{len(keys)} tensors from {ckpt_path}")
    return model