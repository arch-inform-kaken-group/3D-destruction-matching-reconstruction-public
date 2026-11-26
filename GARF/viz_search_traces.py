"""
Visualise search traces on the real evaluated geometry (regenerated with
JomonDataset from the trace's run_config; test seeds are deterministic).

Per sample:
  tree_sample_N.png     MCTS tree with visit counts N and Q values
  cur_sample_N.png      adaCUR rounds: score distribution + new anchors
  plateau_sample_N.png  critic score vs FM iteration per expansion
  assembly_sample_N.gif placement sequence + flow-matched assembly
  assembly_sample_N.mp4 placement + orbit of the final assembly
  summary_sample_N.txt  scores, poses, per-part Chamfer, metrics
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
import imageio.v2 as imageio

from assembly.data.jomon.jomon_dataset import JomonDataset


def load(path):
    with open(path) as f:
        return json.load(f)


def split_cfg(traces):
    cfg = next((t for t in traces if t["type"] == "run_config"), None)
    if cfg is None:
        raise RuntimeError("trace has no run_config; re-run evaluation")
    return cfg, [t for t in traces if t["type"] != "run_config"]


def group(entries):
    g = defaultdict(list)
    for e in entries:
        g[e["sample_idx"]].append(e)
    return g


def real_fragments(ds_kwargs, ds_idx):
    ds = JomonDataset(split="test", **ds_kwargs)
    item = ds[ds_idx]
    ppp, pc = item["points_per_part"], item["pointclouds"]
    ends = np.cumsum(ppp)
    frags, scales = {}, {}
    for p in range(len(ppp)):
        n = int(ppp[p])
        if n:
            s = int(ends[p]) - n
            frags[p] = np.asarray(pc[s:s + n], dtype=np.float64)
            # Ensure scale is a float scalar
            scales[p] = float(np.asarray(item["scale"][p]).reshape(-1)[0])
    return frags, scales, str(item["name"])


def pose_mat(pose):
    p = np.asarray(pose, dtype=np.float64)
    qw, qx, qy, qz = p[3:]
    return Rotation.from_quat([qx, qy, qz, qw]).as_matrix(), p[:3]


def draw_tree(entries, out, title):
    fin = next((e for e in entries if e["type"] == "mcts_final"), None)
    fig, ax = plt.subplots(figsize=(16, 12))
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axis("off")
    
    if fin is None or not fin["nodes"]:
        ax.text(0.5, 0.5, "No MCTS tree data found", ha="center", va="center", fontsize=12)
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return

    chosen_set = set(tuple(fin["chosen_path"][:i]) for i in range(1, len(fin["chosen_path"]) + 1))
    
    # Group nodes by path length for layout
    nodes_by_depth = defaultdict(list)
    for n in fin["nodes"]:
        nodes_by_depth[len(n["path"])].append(n)
        
    if not nodes_by_depth:
        plt.close(fig)
        return

    max_depth = max(nodes_by_depth.keys())
    positions = {}
    
    # Calculate positions
    for d in sorted(nodes_by_depth.keys()):
        layer_nodes = nodes_by_depth[d]
        # Sort by path to ensure consistent ordering
        layer_nodes.sort(key=lambda x: tuple(x["path"]))
        
        for r, n in enumerate(layer_nodes):
            # X increases with depth, Y spreads out within layer
            x = 0.1 + (d / max(max_depth, 1)) * 0.8
            # Add slight jitter if multiple nodes have same path (e.g. STOP vs regular)
            y = 0.9 - (r + 0.5) / len(layer_nodes) * 0.8
            positions[tuple(n["path"])] = (x, y)

    # Draw edges first so they are behind nodes
    for path, (x, y) in positions.items():
        if len(path) > 1:
            parent_path = path[:-1]
            if parent_path in positions:
                px, py = positions[parent_path]
                ax.annotate("", xy=(x, y), xytext=(px, py),
                            arrowprops=dict(arrowstyle="->", color="#CCCCCC", lw=1.0))

    # Draw nodes and labels
    for path, (x, y) in positions.items():
        # Find the node object again to get stats
        node_obj = next(n for n in fin["nodes"] if tuple(n["path"]) == path)
        
        is_chosen = path in chosen_set
        is_stop = node_obj.get("is_stop", False)
        
        # Color coding
        if is_stop:
            color = "#FF5722"  # Orange/Red for STOP
        elif is_chosen:
            color = "#4CAF50"  # Green for chosen path
        else:
            color = "#90A4AE"  # Grey for others
            
        ax.add_patch(plt.Circle((x, y), 0.02, color=color, zorder=5, alpha=0.9))
        
        # Label: Fragment ID or STOP
        label_id = "STOP" if is_stop else str(path[-1])
        stats = f"N={node_obj['N']}\nQ={node_obj['Q']:.2f}"
        
        ax.text(x, y - 0.03, f"{label_id}\n{stats}",
                ha="center", va="top", fontsize=7, fontweight="bold" if is_chosen else "normal")

    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] tree -> {out}")


def draw_cur(entries, out, title):
    rounds = [e for e in entries if e["type"] == "cur_round"]
    if not rounds:
        return
    
    n_rounds = len(rounds)
    fig, axes = plt.subplots(1, n_rounds, figsize=(5 * n_rounds, 4.5), squeeze=False)
    
    for idx, (ax, e) in enumerate(zip(axes[0], rounds)):
        scores = e["scores"]
        if not scores:
            continue
            
        # Separate anchor scores (exact) from rest (approx)
        anchor_ids = set(str(g) for g in e.get("anchor_ids", []))
        new_anchor_ids = set(str(g) for g in e.get("new_anchor_ids", []))
        
        all_vals = sorted(scores.values(), reverse=True)
        x_all = range(len(all_vals))
        
        # Plot all items
        ax.plot(x_all, all_vals, ".", ms=3, alpha=0.5, color="gray", label="all items")
        
        # Highlight anchors
        anchor_scores = [scores[g] for g in anchor_ids if g in scores]
        if anchor_scores:
            # Sort them to match the rank order roughly or just plot against their value
            # For clarity, let's just scatter them at their actual rank if we can find it, 
            # or just show distribution. Here we show them as red dots.
            ax.scatter(range(len(anchor_scores)), sorted(anchor_scores, reverse=True), 
                       c="tab:red", s=30, zorder=5, label="anchors (exact)")
            
        ax.set_title(f"Round {e['round']}\nCE Calls: {e['ce_calls']}")
        ax.set_xlabel("Item Rank (by approx score)")
        ax.set_ylabel("Score")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] cur  -> {out}")


def draw_plateau(entries, out, title):
    ex = [e for e in entries if e["type"] == "mcts_expand" and e.get("critic_history")]
    if not ex:
        return
        
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot up to 20 expansions to avoid clutter
    for i, e in enumerate(ex[:20]):
        hist = e["critic_history"]
        if len(hist) > 1:
            ax.plot(range(len(hist)), hist, "-", lw=1.5, alpha=0.7, 
                    label=f"Sim {e['sim']}: Frag {e['action']}")
            
    ax.set_xlabel("Flow-Matching Iteration")
    ax.set_ylabel("Critic Score (Validity)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] plateau -> {out}")


def frame(frags, scales, placed, poses, ref, chosen, title, azim=35, elev=22, fixed_limits=None):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(title, fontsize=12)
    
    cloud = []
    for i in placed:
        if i not in frags:
            continue
        pose = poses.get(i, np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float64))
        R, t = pose_mat(pose)
        
        # Apply scale BEFORE rotation (GARF convention)
        local_pts = frags[i] * scales[i]
        world_pts = (R @ local_pts.T).T + t
        
        cloud.append(world_pts)
        
        # Color logic
        if i == ref:
            c = "tab:blue"
        elif i in chosen:
            c = "tab:green"
        else:
            c = "tab:orange"
            
        # Subsample for performance
        stride = max(1, len(world_pts) // 1000)
        ax.scatter(world_pts[::stride, 0], world_pts[::stride, 1], world_pts[::stride, 2], 
                   c=c, s=1.5, alpha=0.8, depthshade=False)

    if cloud:
        all_pts = np.concatenate(cloud, 0)
        center = all_pts.mean(0)
        radius = float(np.abs(all_pts - center).max()) * 1.1
        
        # Use fixed limits if provided (for stable animation)
        if fixed_limits:
            xmin, xmax, ymin, ymax, zmin, zmax = fixed_limits
        else:
            xmin, xmax = center[0] - radius, center[0] + radius
            ymin, ymax = center[1] - radius, center[1] + radius
            zmin, zmax = center[2] - radius, center[2] + radius
            
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_zlim(zmin, zmax)
        
        # Return limits for next frame if not provided
        if fixed_limits is None:
            fixed_limits = (xmin, xmax, ymin, ymax, zmin, zmax)

    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    
    return img, fixed_limits


def media(entries, frags, scales, ref, gif, mp4, fps, orbit):
    fm = next((e for e in entries if e["type"] == "flow_matching_result"), None)
    fin = next((e for e in entries if e["type"] == "mcts_final"), None)
    ret = next((e for e in entries if e["type"] == "retrieval_result"), None)
    
    chosen = set(fin["chosen_path"]) if fin else set()
    
    # Determine global bounds for stable camera
    # We'll compute bounds from the final assembled state
    final_poses = {}
    final_placed = []
    if fm:
        final_placed = [int(k) for k in fm["final_poses"]]
        final_poses = {int(k): np.asarray(v) for k, v in fm["final_poses"].items()}
    elif fin:
        final_placed = fin["chosen_path"]
        final_poses = {int(k): np.asarray(v) for k, v in fin["poses"].items()}
        
    # Pre-calculate bounds
    _, limits = frame(frags, scales, final_placed, final_poses, ref, chosen, "", fixed_limits=None)
    
    frames = []
    
    # Start with reference
    img, _ = frame(frags, scales, [ref], {}, ref, chosen, f"Reference Frag {ref}", fixed_limits=limits)
    frames.append(img)
    
    if fin:
        poses = {int(k): np.asarray(v) for k, v in fin["poses"].items()}
        path = fin["chosen_path"]
        for i in range(2, len(path) + 1):
            subset = path[:i]
            img, _ = frame(frags, scales, subset, poses, ref, chosen, 
                           f"MCTS Step {i-1}: {len(subset)} frags", fixed_limits=limits)
            frames.append(img)
            
    if ret and not fin:
        selected = ret["selected"]
        img, _ = frame(frags, scales, [ref] + selected, {}, ref, set(selected), 
                       "Retrieved Top-K", fixed_limits=limits)
        frames.append(img)
        
    if fm:
        placed = [int(k) for k in fm["final_poses"]]
        poses = {int(k): np.asarray(v) for k, v in fm["final_poses"].items()}
        
        # Flow matched result
        img, _ = frame(frags, scales, placed, poses, ref, chosen, 
                       "Flow-Matched Assembly", fixed_limits=limits)
        frames.append(img)
        
        # Save GIF
        imageio.mimsave(gif, frames, fps=fps)
        print(f"[VIZ] gif  -> {gif} ({len(frames)} frames)")
        
        # Save MP4 with orbit
        w = imageio.get_writer(mp4, fps=fps, macro_block_size=1)
        for f_img in frames[:-1]:
            w.append_data(f_img)
            
        # Orbit sequence
        n_orbit = orbit
        for i in range(n_orbit):
            azim = 360 * i / n_orbit
            img, _ = frame(frags, scales, placed, poses, ref, chosen, 
                           f"Orbit {azim:.0f}°", azim=azim, elev=20, fixed_limits=limits)
            w.append_data(img)
            
        w.close()
        print(f"[VIZ] mp4  -> {mp4}")


def summary(entries, name, out):
    with open(out, "w") as f:
        f.write(f"Object: {name}\n")
        f.write("=" * 60 + "\n\n")
        
        for e in entries:
            t = e["type"]
            if t == "cur_round":
                f.write(f"CUR Round {e['round']}:\n")
                f.write(f"  New Anchors: {e['new_anchor_ids']}\n")
                f.write(f"  Total Anchors: {len(e['anchor_ids'])}\n")
                f.write(f"  CE Calls: {e['ce_calls']}\n\n")
                
            elif t == "retrieval_result":
                f.write(f"Retrieval Method: {e['method']}\n")
                f.write(f"  Selected Fragments: {e['selected']}\n")
                f.write(f"  Budget: {e['budget']}, CE Calls: {e['ce_calls']}\n")
                if 'recall_at_budget' in e:
                    f.write(f"  Recall@Budget: {e['recall_at_budget']:.3f}\n")
                f.write("\n")
                
            elif t == "mcts_expand":
                action_str = "STOP" if e.get('is_stop') else f"Frag {e['action']}"
                f.write(f"Expand Sim {e['sim']}: Added {action_str}\n")
                f.write(f"  Path: {e['path']}\n")
                f.write(f"  Prior: {e['prior']:.3f}, Critic: {e['critic']:.3f}\n")
                if e.get('fm_iters', 0) > 0:
                    f.write(f"  FM Refinement: {e['fm_iters']} iters\n")
                f.write("\n")
                
            elif t == "mcts_final":
                f.write(f"MCTS Final Decision:\n")
                f.write(f"  Chosen Path: {e['chosen_path']}\n")
                f.write(f"  Stopped Early: {e.get('stopped_early', False)}\n")
                f.write(f"  Stop Prob: {e.get('stop_prob', 0):.3f}\n")
                f.write(f"  Total Sims: {e['sims']}, CE Calls: {e['ce_calls']}\n\n")
                
            elif t == "flow_matching_result":
                f.write(f"Flow Matching Results:\n")
                f.write(f"  Assembled Fragments: {e['fragment_ids']}\n")
                
                metrics = ["part_acc", "shape_cd", "rmse_r", "rmse_t"]
                for k in metrics:
                    if k in e:
                        f.write(f"  {k.upper()}: {e[k]}\n")
                
                if "part_cd" in e:
                    f.write("\n  Per-Fragment Chamfer Distances:\n")
                    for g, cd in e["part_cd"].items():
                        correct = e.get("part_correct", {}).get(g, False)
                        status = "OK" if correct else "FAIL"
                        f.write(f"    Frag {g}: CD={cd:.6f} [{status}]\n")
                f.write("\n")

    print(f"[VIZ] text -> {out}")


def main():
    ap = argparse.ArgumentParser(description="Visualise GARF search traces")
    ap.add_argument("--trace_path", required=True)
    ap.add_argument("--output_dir", default="viz_output")
    ap.add_argument("--sample_idx", type=int, default=0)
    ap.add_argument("--fps", type=int, default=4)
    ap.add_argument("--orbit_frames", type=int, default=36)
    ap.add_argument("--pottery_dir", default=None)
    a = ap.parse_args()
    
    os.makedirs(a.output_dir, exist_ok=True)
    
    cfg, entries = split_cfg(load(a.trace_path))
    g = group(entries)
    
    if a.sample_idx not in g:
        raise KeyError(f"Sample {a.sample_idx} not found in trace. Available: {sorted(g.keys())}")
        
    s = g[a.sample_idx]
    
    fm = next((e for e in s if e["type"] == "flow_matching_result"), None)
    if fm is None:
        raise RuntimeError("Sample has no flow_matching_result entry")
        
    dk = dict(cfg["dataset"])
    if a.pottery_dir:
        dk["pottery_dir"] = a.pottery_dir
        
    frags, scales, name = real_fragments(dk, fm["dataset_index"])
    print(f"[VIZ] {name}: Regenerated {len(frags)} fragments")
    
    ref = fm["fragment_ids"][0]
    mode = cfg["eval"].get("search_mode", "search")
    
    o = lambda fn: os.path.join(a.output_dir, fn)
    st = f"sample_{a.sample_idx}"
    
    draw_tree(s, o(f"tree_{st}.png"), f"{name} -- {mode}")
    draw_cur(s, o(f"cur_{st}.png"), f"{name} -- CUR Rounds")
    draw_plateau(s, o(f"plateau_{st}.png"), f"{name} -- FM Plateau")
    
    media(s, frags, scales, ref, 
          o(f"assembly_{st}.gif"), 
          o(f"assembly_{st}.mp4"),
          a.fps, a.orbit_frames)
          
    summary(s, name, o(f"summary_{st}.txt"))


if __name__ == "__main__":
    main()