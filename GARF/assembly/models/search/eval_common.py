"""Shared evaluation plumbing: pool, anchors, batch filtering, GARF ODE, scoring."""
import random
import torch

from .common import (part_slice, part_feats, sample_tokens, normalize_quat,
                     encode_clouds, apply_pose, cloud_tokens)
from .metrics import (calc_part_acc, calc_shape_cd, calc_part_acc_weighted,
                      calc_shape_cd_weighted, rot_metrics, trans_metrics)


def build_pool(batch, b, feats, K, seed, mixed_pool=False):
    """Candidate items for object b; mixed_pool adds other objects as distractors."""
    ppp = batch["points_per_part"]
    B, P = ppp.shape
    owners = [b] + [o for o in range(B) if o != b] if mixed_pool else [b]
    items, target = [], set()
    for o in owners:
        for idx in torch.where(ppp[o] > 0)[0].tolist():
            pts, nrm, s = part_slice(batch, o, idx)
            pf = part_feats(feats, ppp, o, idx)
            g = torch.Generator(device=pts.device).manual_seed(int(seed) + 101 * o + idx)
            xyz, tok = sample_tokens(pts, pf, K, g)
            gid = o * P + idx
            gt = torch.cat([batch["translations"][o, idx], batch["quaternions"][o, idx]])
            items.append({"gid": gid, "owner": o, "part": idx, "pts": pts, "nrm": nrm,
                          "scale": s, "pose": gt, "pooled": pf.mean(0),
                          "tokens": (xyz, tok)})
            if o == b:
                target.add(gid)
    ref_idx = int(torch.where(batch["ref_part"][b])[0][0].item())
    return items, target, ref_idx


def world_query(frac_seg, item, K, seed):
    """
    Query descriptor matching TRAINING: a fragment placed at its GT pose and
    re-encoded, not the raw local cloud. train_search._samples always calls
    merge_world, so a local-frame query is out of distribution.
    Returns (xyz, tok, pooled).
    """
    p = item["pose"]
    w, wn = apply_pose(item["pts"], item["nrm"], p[:3], p[3:], item["scale"])
    return cloud_tokens(frac_seg, w, wn, K, seed)


@torch.no_grad()
def build_anchor_queries(train_dataset, n_anchors, frac_seg, K, device, seed):
    """
    Fixed anchor queries from the TRAIN split only (adaCUR's Q_train).
    Each anchor is placed at its GT pose and re-encoded, matching the query
    distribution the cross-encoder was trained on.
    """
    rng = random.Random(seed)
    ds = train_dataset
    idxs = rng.sample(range(len(ds)), min(n_anchors, len(ds)))
    out = []
    for i in idxs:
        item = ds[i]
        batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v])
                 for k, v in item.items()}
        ppp = batch["points_per_part"]
        p = rng.choice(torch.where(ppp[0] > 0)[0].tolist())
        pts, nrm, s = part_slice(batch, 0, p)
        # JomonDataset returns CPU tensors; the encoder lives on `device`.
        pts, nrm, s = pts.to(device), nrm.to(device), s.to(device)
        pose = torch.cat([batch["translations"][0, p],
                          batch["quaternions"][0, p]]).to(device)
        w, wn = apply_pose(pts, nrm, pose[:3], pose[3:], s)
        out.append(cloud_tokens(frac_seg, w, wn, K, seed + i)[:2])
    return out


def filter_batch(batch, b, keep, ref_idx):
    """Restrict to one object and a fragment subset (local part ids)."""
    ppp = batch["points_per_part"]
    B, P = ppp.shape
    out = {}
    for k, v in batch.items():
        if k == "graph" and torch.is_tensor(v) and v.dim() == 3:
            out[k] = v[b:b + 1][:, keep][:, :, keep]
        elif torch.is_tensor(v):
            if v.dim() >= 2 and v.shape[0] == B and v.shape[1] == P:
                out[k] = v[b:b + 1, keep]
            elif v.dim() >= 1 and v.shape[0] == B:
                out[k] = v[b:b + 1]
            else:
                out[k] = v
        elif isinstance(v, (list, tuple)):
            out[k] = [v[b]] if len(v) == B else v
        else:
            out[k] = v
    out["points_per_part"] = ppp[b, keep].unsqueeze(0)
    out["num_parts"] = torch.tensor([len(keep)], device=ppp.device, dtype=torch.long)
    out["redundancy"] = torch.zeros(1, device=ppp.device, dtype=torch.long)
    if batch["pointclouds"].dim() == 3:
        ends = torch.cumsum(ppp[b], 0)
        cl, nl = [], []
        for idx in keep:
            n = int(ppp[b, idx].item())
            s = int(ends[idx].item()) - n
            cl.append(batch["pointclouds"][b, s:s + n])
            nl.append(batch["pointclouds_normals"][b, s:s + n])
        out["pointclouds"] = torch.cat(cl, 0).unsqueeze(0)
        out["pointclouds_normals"] = torch.cat(nl, 0).unsqueeze(0)
        out["fracture_surface_gt"] = torch.zeros(
            1, out["pointclouds"].shape[1], dtype=torch.int8, device=ppp.device)
    ref = torch.zeros(1, len(keep), dtype=torch.bool, device=ppp.device)
    ref[0, keep.index(ref_idx) if ref_idx in keep else 0] = True
    out["ref_part"] = ref
    return out


@torch.no_grad()
def flow_match(garf, data_dict, initial_poses=None, noise=0.0, anchor_free=False):
    """
    GARF ODE. Mirrors DenoiserBase.test_step: half poses, reference pinned each
    step, fp16 autocast (GARF's trainer/default.yaml sets precision=16-mixed).
    """
    pv = data_dict["points_per_part"] != 0
    scale = data_dict["scale"][pv]
    ref = data_dict["ref_part"][pv]
    if anchor_free:
        ref = torch.zeros_like(ref)
    gt = torch.cat([data_dict["translations"][pv], data_dict["quaternions"][pv]], -1)
    x = normalize_quat(initial_poses[pv].clone()) if initial_poses is not None \
        else normalize_quat(torch.randn_like(gt))
    if (~ref).any() and noise > 0:
        x[~ref] = normalize_quat(x[~ref] + torch.randn_like(x[~ref]) * noise)
    x[ref] = gt[ref]
    initial = x.clone()
    x = x.half(); gt_h = gt.half()
    latent = garf._extract_features(data_dict)
    sched = garf.val_noise_scheduler
    sched.set_timesteps(garf.inference_config.get("num_inference_steps", 20))
    on_cuda = x.is_cuda
    with torch.autocast(device_type="cuda" if on_cuda else "cpu",
                        dtype=torch.float16, enabled=on_cuda):
        for t in sched.timesteps:
            ts = t.reshape(-1).repeat(x.shape[0]).to(x.device)
            o = garf.denoiser(x=x, timesteps=ts, latent=latent,
                              part_valids=pv, scale=scale, ref_part=ref)
            x = sched.step(o["pred"], t, x).prev_sample
            x[ref] = gt_h[ref].to(x.dtype)
    return normalize_quat(x.float()), initial


@torch.no_grad()
def score_batch(mod, batch, pred_t, pred_q, tracer, tag):
    ppp = batch["points_per_part"]
    valid = ppp != 0
    B, P = ppp.shape
    n_parts = batch["num_parts"]
    red = batch.get("redundancy", torch.zeros_like(n_parts))
    clean = (torch.cumsum(valid.long(), -1) <= (n_parts - red)[:, None]) & valid
    gt_t, gt_q = batch["translations"], batch["quaternions"]
    pts = batch["pointclouds"]
    if pts.dim() == 4:
        N = pts.shape[2]
        sc = pts * batch["scale"].unsqueeze(-1).expand(-1, -1, N, -1)
        acc, ok, cd = calc_part_acc(sc, pred_t, gt_t, pred_q, gt_q, clean)
        shape = calc_shape_cd(sc, pred_t, gt_t, pred_q, gt_q, clean)
    else:
        s = batch["scale"][valid].repeat_interleave(ppp[valid], dim=0)
        sc = (pts.reshape(-1, 3) * s).view(pts.shape[0], pts.shape[1], 3)
        acc, ok, cd = calc_part_acc_weighted(
            sc, gt_t[valid], gt_q[valid], pred_t[valid], pred_q[valid], ppp, valid, clean)
        shape = calc_shape_cd_weighted(
            sc, gt_t[valid], gt_q[valid], pred_t[valid], pred_q[valid], ppp, valid, clean)
    rr = rot_metrics(pred_q, gt_q, clean, "rmse")
    rt = trans_metrics(pred_t, gt_t, clean, "rmse")
    mod.acc_list.append(acc); mod.cd_list.append(shape)
    mod.rr_list.append(rr); mod.rt_list.append(rt)
    for b in range(B):
        name = str(batch["name"][b])
        print(f"[{tag}] {name}: PA={acc[b]:.4f} CD={shape[b]:.6f} "
              f"RMSE_R={rr[b]:.3f} RMSE_T={rt[b]:.4f}")
        tracer.attach_metrics(
            name,
            part_cd={str(p): float(cd[b, p]) for p in range(P) if bool(valid[b, p])},
            part_correct={str(p): bool(ok[b, p]) for p in range(P) if bool(valid[b, p])},
            part_acc=float(acc[b]), shape_cd=float(shape[b]),
            rmse_r=float(rr[b]), rmse_t=float(rt[b]))
    for k, v in (("part_acc", acc), ("shape_cd", shape), ("rmse_r", rr), ("rmse_t", rt)):
        mod.log(f"test/{k}", v.mean(), prog_bar=True, batch_size=B)


def report(mod, tracer, filename, tag):
    tracer.save(filename)
    if not mod.acc_list:
        return
    pa = torch.cat(mod.acc_list).mean(); cd = torch.cat(mod.cd_list).mean()
    rr = torch.cat(mod.rr_list).mean(); rt = torch.cat(mod.rt_list).mean()
    print("\n" + "=" * 56)
    print(f"EPOCH METRICS -- {tag}")
    print(f"  Part Accuracy   : {pa:.4f}")
    print(f"  Shape CD        : {cd:.6f}")
    print(f"  RMSE Rotation   : {rr:.4f} deg")
    print(f"  RMSE Translation: {rt:.4f}")
    print("=" * 56 + "\n")
    for k, v in (("part_acc", pa), ("shape_cd", cd), ("rmse_r", rr), ("rmse_t", rt)):
        mod.log(f"eval/{k}", v)
    mod.acc_list, mod.cd_list, mod.rr_list, mod.rt_list = [], [], [], []