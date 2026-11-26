"""
GARF flow matching used as a pose refiner inside the search.

A 2-part data_dict is built for (fixed assembly, candidate):
  part 0 : merged assembly cloud in WORLD coordinates, identity pose, scale 1,
           marked as the reference so GARF pins it.
  part 1 : candidate in its stored normalised LOCAL coordinates with its true
           scale, so that  quaternion_apply(q, local*scale) + t == world.
This is exactly the relation GARF's own evaluator uses, so the frozen denoiser
is being asked a question it was trained on.

The ODE loop mirrors DenoiserBase.test_step: half precision poses, reference
pinned to GT every step, val_noise_scheduler.set_timesteps / .step(...).prev_sample.

fm_plateau_refine iterates whole FM sessions, scoring each refined pose with the
tree scorer's pose-conditioned critic and stopping on a plateau.  Everything
runs under no_grad: GARF is frozen and no pose-gradient loop exists, so there
is no parameter-gradient pollution.
"""
import torch

from .common import PlateauDetector, normalize_quat


def build_pair_batch(asm_pts, asm_nrm, cand_pts, cand_nrm, cand_scale):
    dev = asm_pts.device
    n_a, n_c = asm_pts.shape[0], cand_pts.shape[0]
    quat = torch.zeros(1, 2, 4, device=dev); quat[..., 0] = 1.0
    ref = torch.zeros(1, 2, dtype=torch.bool, device=dev); ref[0, 0] = True
    graph = torch.zeros(1, 2, 2, dtype=torch.bool, device=dev)
    graph[0, 0, 1] = graph[0, 1, 0] = True
    return {
        "pointclouds": torch.cat([asm_pts, cand_pts], 0).unsqueeze(0),
        "pointclouds_normals": torch.cat([asm_nrm, cand_nrm], 0).unsqueeze(0),
        "fracture_surface_gt": torch.zeros(1, n_a + n_c, dtype=torch.int8, device=dev),
        "points_per_part": torch.tensor([[n_a, n_c]], device=dev, dtype=torch.long),
        "scale": torch.tensor([[[1.0], [float(cand_scale)]]], device=dev),
        "translations": torch.zeros(1, 2, 3, device=dev),
        "quaternions": quat,
        "ref_part": ref,
        "graph": graph,
        "num_parts": torch.tensor([2], device=dev, dtype=torch.long),
        "redundancy": torch.zeros(1, device=dev, dtype=torch.long),
    }


@torch.no_grad()
def fm_solve(garf, pair_batch, init_pose=None, num_steps=20, noise_std=0.0):
    """
    One FM session on the pair.  init_pose (7,) seeds the candidate; None starts
    from random noise.  Returns the refined candidate pose (7,), float32.

    The ODE loop runs under torch.autocast(fp16), reproducing the environment
    GARF's denoiser expects: configs/trainer/default.yaml sets precision=16-mixed,
    so DenoiserBase.test_step's .half() poses meet fp32 Linear weights inside an
    autocast context.  Without it, F.linear raises Half/Float dtype mismatch.
    """
    pv = pair_batch["points_per_part"] != 0
    scale = pair_batch["scale"][pv]
    ref = pair_batch["ref_part"][pv]
    gt = torch.cat([pair_batch["translations"][pv],
                    pair_batch["quaternions"][pv]], dim=-1)
    x = torch.zeros_like(gt); x[:, 3] = 1.0
    if init_pose is None:
        x[1, :3] = torch.randn(3, device=gt.device)
        q = torch.randn(4, device=gt.device)
        x[1, 3:] = q / (q.norm() + 1e-8)
    else:
        x[1] = normalize_quat(init_pose.to(gt.device).reshape(1, 7))[0]
        if noise_std > 0:
            x[1] = x[1] + torch.randn(7, device=gt.device) * noise_std
            x[1] = normalize_quat(x[1].unsqueeze(0))[0]
    x[ref] = gt[ref]

    x = x.half()
    gt_h = gt.half()
    latent = garf._extract_features(pair_batch)
    sched = garf.val_noise_scheduler
    sched.set_timesteps(num_inference_steps=int(num_steps))
    on_cuda = x.is_cuda
    with torch.autocast(device_type="cuda" if on_cuda else "cpu",
                        dtype=torch.float16, enabled=on_cuda):
        for t in sched.timesteps:
            ts = t.reshape(-1).repeat(x.shape[0]).to(x.device)
            out = garf.denoiser(x=x, timesteps=ts, latent=latent,
                                part_valids=pv, scale=scale, ref_part=ref)
            x = sched.step(out["pred"], t, x).prev_sample
            x[ref] = gt_h[ref].to(x.dtype)
    return normalize_quat(x.float())[1]


@torch.no_grad()
def fm_plateau_refine(garf, scorer, cls, pair_batch, first_pose,
                      max_iters=4, num_steps=20, patience=2, min_delta=0.005,
                      noise_std=0.0):
    """
    Iterative flow-matching refinement with plateau stopping.

    Each iteration runs a full FM session seeded with the best pose so far,
    then scores it with the pose-conditioned critic.  Returns
    (best_pose, best_score, iterations, history).  GARF and scorer are frozen;
    nothing here touches a parameter gradient.
    """
    det = PlateauDetector(patience=patience, min_delta=min_delta)
    best_pose = normalize_quat(first_pose.detach().reshape(1, 7))[0]
    best_score = float(scorer.critic(cls, best_pose.unsqueeze(0))[0])
    hist = [best_score]
    iters = 0
    for _ in range(max_iters):
        cand = fm_solve(garf, pair_batch, best_pose, num_steps, noise_std)
        score = float(scorer.critic(cls, cand.unsqueeze(0))[0])
        iters += 1
        hist.append(score)
        if score > best_score:
            best_score, best_pose = score, cand
        if det.step(score):
            break
    return best_pose, best_score, iters, hist