"""
GARF-identical assembly metrics, transcribed from
assembly/models/denoiser/modules/evaluation/evaluator.py and the call sites in
DenoiserBase.test_step.  Jomon concatenates fragments, so the *_weighted
functions are the ones exercised; both layouts are implemented.

No filtering: fragments the search never placed keep an identity pose and fail
the per-part Chamfer threshold, lowering Part Accuracy naturally.
"""
import torch
import pytorch3d.transforms as p3dt
from pytorch3d.loss.chamfer import chamfer_distance


def transform_pc(trans, rot, pts):
    B, P, N, _ = pts.shape
    out = p3dt.quaternion_apply(rot.reshape(B * P, 4).unsqueeze(1),
                                pts.reshape(B * P, N, 3)).view(B, P, N, 3)
    return out + trans.unsqueeze(2)


def quaternion_to_euler(quat, to_degree=False):
    B, P, _ = quat.shape
    mat = p3dt.quaternion_to_matrix(quat.reshape(B * P, 4))
    e = p3dt.matrix_to_euler_angles(mat, "XYZ").view(B, P, 3)
    return e * (180.0 / torch.pi) if to_degree else e


def _segment_mean_csr(src, indptr):
    n = indptr.numel() - 1
    lengths = (indptr[1:] - indptr[:-1]).to(src.dtype).clamp(min=1)
    group = torch.arange(n, device=src.device).repeat_interleave(indptr[1:] - indptr[:-1])
    if src.dim() == 1:
        out = torch.zeros(n, device=src.device, dtype=src.dtype)
        out.index_add_(0, group, src)
        return out / lengths
    out = torch.zeros(n, src.shape[-1], device=src.device, dtype=src.dtype)
    out.index_add_(0, group, src)
    return out / lengths.unsqueeze(-1)


def _valid_mean(per_part, valids):
    per_part = torch.nan_to_num(per_part, nan=0.0)
    v = valids.float().detach()
    return (per_part * v).sum(1) / v.sum(1).clamp(min=1)


@torch.no_grad()
def trans_metrics(t1, t2, valids, metric="rmse"):
    d = t1 - t2
    per = d.pow(2).mean(-1) if metric == "mse" else (
        d.pow(2).mean(-1).sqrt() if metric == "rmse" else d.abs().mean(-1))
    return _valid_mean(per, valids)


@torch.no_grad()
def rot_metrics(r1, r2, valids, metric="rmse"):
    a = (quaternion_to_euler(r1, True) - quaternion_to_euler(r2, True)).abs()
    d = torch.minimum(a, 360.0 - a)
    per = d.pow(2).mean(-1) if metric == "mse" else (
        d.pow(2).mean(-1).sqrt() if metric == "rmse" else d.abs().mean(-1))
    return _valid_mean(per, valids)


@torch.no_grad()
def calc_part_acc(pts, t1, t2, r1, r2, valids, threshold=0.01):
    B, P = pts.shape[:2]
    a = transform_pc(t1, r1, pts).flatten(0, 1)
    b = transform_pc(t2, r2, pts).flatten(0, 1)
    cd, _ = chamfer_distance(a, b, single_directional=False,
                             point_reduction="mean", batch_reduction=None)
    cd = cd.view(B, P).type_as(pts)
    correct = (cd < threshold) & valids.bool()
    return correct.sum(-1) / valids.bool().sum(-1).clamp(min=1), correct, cd


@torch.no_grad()
def calc_shape_cd(pts, t1, t2, r1, r2, valids):
    B, P, N, _ = pts.shape
    pts = pts.detach().clone().masked_fill(~valids.bool()[..., None, None], 1e3)
    a = transform_pc(t1, r1, pts).flatten(1, 2)
    b = transform_pc(t2, r2, pts).flatten(1, 2)
    d, _ = chamfer_distance(a, b, single_directional=False,
                            point_reduction=None, batch_reduction=None)
    return _valid_mean((d[0] + d[1]).view(B, P, N).mean(-1), valids)


def _flat_to_padded(flat, counts):
    n, m = counts.numel(), int(counts.max().item())
    out = torch.zeros(n, m, 3, device=flat.device, dtype=flat.dtype)
    rows = torch.arange(n, device=flat.device).unsqueeze(1).expand(-1, m)
    cols = torch.arange(m, device=flat.device).unsqueeze(0).expand(n, -1)
    mask = cols < counts.unsqueeze(1)
    out[rows[mask], cols[mask]] = flat
    return out


def _apply_flat(pts, trans, rot, counts):
    return p3dt.quaternion_apply(rot.repeat_interleave(counts, 0), pts) + \
        trans.repeat_interleave(counts, 0)


@torch.no_grad()
def calc_part_acc_weighted(pts, gt_trans, gt_rots, pred_trans, pred_rots,
                           points_per_part, part_valids, part_valids_wo_redundancy,
                           threshold=0.01):
    B, P = part_valids.shape
    counts = points_per_part[part_valids]
    flat = pts.reshape(-1, 3)
    g = _flat_to_padded(_apply_flat(flat, gt_trans, gt_rots, counts).detach(), counts)
    p = _flat_to_padded(_apply_flat(flat, pred_trans, pred_rots, counts).detach(), counts)
    cd, _ = chamfer_distance(x=g, y=p, x_lengths=counts, y_lengths=counts,
                             single_directional=False, point_reduction="mean",
                             batch_reduction=None)
    correct = (cd < threshold).float()
    padded = torch.zeros(B, P, device=pts.device)
    padded[part_valids] = correct
    padded[~part_valids_wo_redundancy] = 0.0
    acc = padded.sum(-1) / part_valids_wo_redundancy.sum(-1).clamp(min=1)
    cd_pad = torch.zeros(B, P, device=pts.device)
    cd_pad[part_valids] = cd
    ok_pad = torch.zeros(B, P, dtype=torch.bool, device=pts.device)
    ok_pad[part_valids] = correct.bool()
    return acc, ok_pad, cd_pad


@torch.no_grad()
def calc_shape_cd_weighted(pts, gt_trans, gt_rots, pred_trans, pred_rots,
                           points_per_part, part_valids, part_valids_wo_redundancy):
    B, N_sum, _ = pts.shape
    counts = points_per_part[part_valids]
    flat = pts.reshape(-1, 3)
    g = _apply_flat(flat, gt_trans, gt_rots, counts).detach()
    p = _apply_flat(flat, pred_trans, pred_rots, counts).detach()
    if (part_valids_wo_redundancy != part_valids).any():
        red = (part_valids & ~part_valids_wo_redundancy)[part_valids]
        m = red.repeat_interleave(counts, 0)
        g[m] = 1e3; p[m] = 1e3
    d, _ = chamfer_distance(x=g.view(B, N_sum, 3), y=p.view(B, N_sum, 3),
                            single_directional=False, point_reduction=None,
                            batch_reduction=None)
    per_point = d[0] + d[1]
    off = torch.cat([torch.zeros((B, 1), device=points_per_part.device,
                                 dtype=points_per_part.dtype),
                     points_per_part.cumsum(-1)], dim=-1).long()
    per_part = torch.stack([_segment_mean_csr(per_point[b], off[b]) for b in range(B)])
    return _valid_mean(per_part, part_valids_wo_redundancy)