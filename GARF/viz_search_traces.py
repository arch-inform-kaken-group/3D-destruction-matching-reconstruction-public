"""
Visualization script for search experiment traces.
Produces:
  1. Tree diagram (PNG) showing beam search topology
  2. Assembly GIF showing progressive fragment selection
  3. MP4 video with rotating 3D view of the assembly process

Usage:
    python viz_search_traces.py \
        --trace_path traces/mcts/mcts_traces.json \
        --data_root ../breaking_bad_vol.hdf5 \
        --output_dir viz_output/ \
        --sample_idx 0
"""

import argparse
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from pathlib import Path
from collections import defaultdict

try:
    import imageio.v2 as imageio
except ImportError:
    import imageio

try:
    import trimesh
    from trimesh.creation import axis
    HAS_TRIMESH = True
except ImportError:
    HAS_TRIMESH = False


def load_traces(trace_path: str):
    with open(trace_path, "r") as f:
        return json.load(f)


def group_traces_by_sample(traces):
    """Group trace entries by sample_idx."""
    grouped = defaultdict(list)
    for entry in traces:
        grouped[entry["sample_idx"]].append(entry)
    return grouped


def build_tree_structure(sample_traces):
    """Build a tree from MCTS trace entries for visualization."""
    mcts_steps = [t for t in sample_traces if t["type"] == "mcts_step"]
    consensus = [t for t in sample_traces if t["type"] == "mcts_consensus"]
    fm_result = [t for t in sample_traces if t["type"] == "flow_matching_result"]

    # Organize by step and beam_id
    tree = defaultdict(lambda: defaultdict(list))
    for entry in mcts_steps:
        step = entry["step"]
        beam_id = entry["beam_id"]
        tree[step][beam_id].append(entry)

    return {
        "tree": tree,
        "consensus": consensus[0] if consensus else None,
        "fm_result": fm_result[0] if fm_result else None,
    }


def draw_tree_diagram(tree_data, output_path, title="MCTS Beam Search Tree"):
    """Draw the beam search tree as a matplotlib figure."""
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axis("off")

    tree = tree_data["tree"]
    consensus = tree_data["consensus"]

    if not tree:
        ax.text(0.5, 0.5, "No tree data found", ha="center", va="center")
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        return

    # Layout: each step is a column, each beam path is a row
    max_steps = max(tree.keys()) + 1
    max_beams = max(len(tree[s]) for s in tree.keys()) if tree else 1

    # Position nodes
    node_positions = {}
    node_colors = {}

    # Root node
    root_x, root_y = 0.5, 0.9
    node_positions[("root",)] = (root_x, root_y)
    node_colors[("root",)] = "#4CAF50"

    consensus_frags = set()
    if consensus:
        consensus_frags = set(consensus.get("consensus_fragments", []))

    for step in sorted(tree.keys()):
        beams = tree[step]
        num_beams = len(beams)
        for beam_id in sorted(beams.keys()):
            entries = beams[beam_id]
            x = 0.15 + (step / max(max_steps - 1, 1)) * 0.7
            y = 0.8 - (beam_id / max(num_beams, 1)) * 0.6

            # Get the fragments selected in this beam path
            if entries:
                frags = entries[-1]["selected_fragments"]
                score = entries[-1]["cumulative_score"]
                label = f"Step {step}\nBeam {beam_id}\nFrags: {frags}\nScore: {score:.3f}"
            else:
                label = f"Step {step}\nBeam {beam_id}"

            node_key = (step, beam_id)
            node_positions[node_key] = (x, y)

            # Color based on whether fragments are in consensus
            if entries:
                frags_set = set(entries[-1]["selected_fragments"])
                overlap = len(frags_set & consensus_frags)
                if overlap == len(frags_set) and len(frags_set) > 0:
                    node_colors[node_key] = "#4CAF50"  # Green: all in consensus
                elif overlap > 0:
                    node_colors[node_key] = "#FFC107"  # Yellow: partial
                else:
                    node_colors[node_key] = "#F44336"  # Red: no overlap
            else:
                node_colors[node_key] = "#9E9E9E"

    # Draw edges
    for step in sorted(tree.keys()):
        if step == 0:
            # Connect root to first step beams
            for beam_id in tree[step]:
                if (0, beam_id) in node_positions:
                    x1, y1 = node_positions[("root",)]
                    x2, y2 = node_positions[(0, beam_id)]
                    ax.annotate(
                        "", xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(arrowstyle="->", color="#666", lw=1.5)
                    )
        else:
            # Connect previous step to current step
            prev_beams = tree.get(step - 1, {})
            curr_beams = tree[step]
            for prev_bid in prev_beams:
                for curr_bid in curr_beams:
                    if (step - 1, prev_bid) in node_positions and (step, curr_bid) in node_positions:
                        x1, y1 = node_positions[(step - 1, prev_bid)]
                        x2, y2 = node_positions[(step, curr_bid)]
                        ax.annotate(
                            "", xy=(x2, y2), xytext=(x1, y1),
                            arrowprops=dict(arrowstyle="->", color="#999", lw=1.0, alpha=0.5)
                        )

    # Draw nodes
    for key, (x, y) in node_positions.items():
        color = node_colors.get(key, "#9E9E9E")
        circle = plt.Circle((x, y), 0.03, color=color, alpha=0.8, zorder=5)
        ax.add_patch(circle)
        if key == ("root",):
            ax.text(x, y - 0.05, "ROOT", ha="center", va="top", fontsize=8, fontweight="bold")
        else:
            step, beam_id = key
            entries = tree.get(step, {}).get(beam_id, [])
            if entries:
                frags = entries[-1]["selected_fragments"]
                ax.text(x, y - 0.05, f"{frags}", ha="center", va="top", fontsize=6)

    # Legend
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#4CAF50", markersize=10, label="Consensus Match"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFC107", markersize=10, label="Partial Overlap"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#F44336", markersize=10, label="No Overlap"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=10)

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Tree diagram saved to {output_path}")


def render_assembly_frame(
    fragment_points: dict,
    selected_frags: list,
    poses: dict,
    ref_idx: int,
    consensus_frags: set,
    title: str = "",
    figsize=(10, 10),
):
    """Render a single frame of the assembly using trimesh."""
    if not HAS_TRIMESH:
        # Fallback: matplotlib 3D scatter
        return _render_assembly_matplotlib(
            fragment_points, selected_frags, poses, ref_idx, consensus_frags, title, figsize
        )

    scene = trimesh.Scene()

    for frag_idx in selected_frags:
        if frag_idx not in fragment_points:
            continue

        pts = np.array(fragment_points[frag_idx])
        pose = poses.get(frag_idx, np.zeros(7))

        # Apply pose: R @ pts + t
        trans = pose[:3]
        quat = pose[3:]  # w, x, y, z

        # Convert quaternion to rotation matrix
        from scipy.spatial.transform import Rotation as R
        rot_mat = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()  # scipy uses x,y,z,w

        transformed_pts = (rot_mat @ pts.T).T + trans

        # Color coding
        if frag_idx == ref_idx:
            color = [0, 100, 255, 200]  # Blue: reference
        elif frag_idx in consensus_frags:
            color = [0, 255, 100, 200]  # Green: consensus
        else:
            color = [255, 100, 0, 200]  # Orange: selected but not consensus

        pc = trimesh.PointCloud(vertices=transformed_pts, colors=color)
        scene.add_geometry(pc)

    # Add coordinate axes
    scene.add_geometry(axis(axis_length=0.5))

    # Render
    try:
        image = scene.save_image(resolution=(800, 800))
        return np.frombuffer(image, dtype=np.uint8).reshape(800, 800, -1)
    except Exception:
        return _render_assembly_matplotlib(
            fragment_points, selected_frags, poses, ref_idx, consensus_frags, title, figsize
        )


def _render_assembly_matplotlib(
    fragment_points, selected_frags, poses, ref_idx, consensus_frags, title, figsize
):
    """Fallback 3D rendering using matplotlib."""
    from scipy.spatial.transform import Rotation as R

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(title, fontsize=10)

    for frag_idx in selected_frags:
        if frag_idx not in fragment_points:
            continue

        pts = np.array(fragment_points[frag_idx])
        pose = poses.get(frag_idx, np.zeros(7))

        trans = pose[:3]
        quat = pose[3:]
        rot_mat = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        transformed_pts = (rot_mat @ pts.T).T + trans

        if frag_idx == ref_idx:
            color = "blue"
            label = f"Ref (frag {frag_idx})"
        elif frag_idx in consensus_frags:
            color = "green"
            label = f"Consensus (frag {frag_idx})"
        else:
            color = "orange"
            label = f"Selected (frag {frag_idx})"

        # Subsample for rendering speed
        step = max(1, len(transformed_pts) // 500)
        ax.scatter(
            transformed_pts[::step, 0],
            transformed_pts[::step, 1],
            transformed_pts[::step, 2],
            c=color, s=1, alpha=0.6, label=label if frag_idx == selected_frags[0] else ""
        )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend(fontsize=8, loc="upper right")

    fig.canvas.draw()
    image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return image


def create_assembly_gif(
    tree_data,
    fragment_points: dict,
    ref_idx: int,
    output_path: str,
    fps: int = 4,
):
    """Create a GIF showing progressive assembly."""
    consensus = tree_data["consensus"]
    consensus_frags = set(consensus.get("consensus_fragments", [])) if consensus else set()
    fm_result = tree_data["fm_result"]

    # Get poses from flow matching result or consensus
    if fm_result:
        initial_poses = {int(k): np.array(v) for k, v in fm_result["initial_poses"].items()}
    else:
        initial_poses = {}

    tree = tree_data["tree"]
    frames = []

    # Frame 0: Just the reference piece
    frame = render_assembly_frame(
        fragment_points, [ref_idx], {ref_idx: np.zeros(7)},
        ref_idx, consensus_frags,
        title=f"Step 0: Reference Fragment {ref_idx}"
    )
    frames.append(frame)

    # Frame for each step
    for step in sorted(tree.keys()):
        beams = tree[step]
        if not beams:
            continue

        # Take the best beam at this step
        best_beam_id = list(beams.keys())[0]
        entries = beams[best_beam_id]
        if not entries:
            continue

        selected = entries[-1]["selected_fragments"]
        step_poses = {}
        for entry in entries:
            for k, v in entry["candidate_poses"].items():
                step_poses[int(k)] = np.array(v)
        step_poses[ref_idx] = np.zeros(7)

        frame = render_assembly_frame(
            fragment_points, selected, step_poses,
            ref_idx, consensus_frags,
            title=f"Step {step}: Selected {len(selected)} fragments"
        )
        frames.append(frame)

    # Final frame: consensus result
    if consensus_frags:
        frame = render_assembly_frame(
            fragment_points, list(consensus_frags), initial_poses,
            ref_idx, consensus_frags,
            title=f"Consensus: {len(consensus_frags)} fragments"
        )
        frames.append(frame)

    if frames:
        imageio.mimsave(output_path, frames, fps=fps)
        print(f"GIF saved to {output_path} ({len(frames)} frames)")


def create_assembly_mp4(
    tree_data,
    fragment_points: dict,
    ref_idx: int,
    output_path: str,
    fps: int = 10,
    num_rotation_frames: int = 36,
):
    """Create an MP4 with rotating 3D view of the final assembly."""
    consensus = tree_data["consensus"]
    consensus_frags = set(consensus.get("consensus_fragments", [])) if consensus else set()
    fm_result = tree_data["fm_result"]

    if fm_result:
        final_poses = {int(k): np.array(v) for k, v in fm_result["final_poses"].items()}
    else:
        final_poses = {}

    frames = []

    # Assembly progression frames
    tree = tree_data["tree"]
    for step in sorted(tree.keys()):
        beams = tree[step]
        if not beams:
            continue
        best_beam_id = list(beams.keys())[0]
        entries = beams[best_beam_id]
        if not entries:
            continue

        selected = entries[-1]["selected_fragments"]
        step_poses = {int(k): np.array(v) for k, v in entries[-1]["candidate_poses"].items()}
        step_poses[ref_idx] = np.zeros(7)

        frame = render_assembly_frame(
            fragment_points, selected, step_poses,
            ref_idx, consensus_frags,
            title=f"Assembly Step {step}"
        )
        frames.append(frame)

    # Rotation frames for final assembly
    if consensus_frags:
        for rot_i in range(num_rotation_frames):
            angle = 2 * np.pi * rot_i / num_rotation_frames
            # Simple rotation by modifying the view (approximation)
            frame = render_assembly_frame(
                fragment_points, list(consensus_frags), final_poses,
                ref_idx, consensus_frags,
                title=f"Final Assembly (rot {rot_i}/{num_rotation_frames})"
            )
            frames.append(frame)

    if frames:
        writer = imageio.get_writer(output_path, fps=fps)
        for frame in frames:
            writer.append_data(frame)
        writer.close()
        print(f"MP4 saved to {output_path} ({len(frames)} frames)")


def load_fragment_points_from_data(data_root: str, sample_idx: int):
    """
    Load fragment point clouds from the dataset.
    This is a placeholder that should be adapted to your specific data format.
    """
    # For Breaking Bad HDF5 format:
    import h5py
    try:
        with h5py.File(data_root, "r") as f:
            # Adjust keys based on your dataset structure
            keys = list(f.keys())
            if sample_idx < len(keys):
                sample = f[keys[sample_idx]]
                if "pointclouds" in sample:
                    return {i: sample["pointclouds"][i] for i in range(len(sample["pointclouds"]))}
    except Exception as e:
        print(f"Warning: Could not load point clouds from {data_root}: {e}")

    # Fallback: generate random points for visualization
    print("Using random point clouds for visualization (no data loaded)")
    return {i: np.random.randn(500, 3) * 0.1 for i in range(10)}


def main():
    parser = argparse.ArgumentParser(description="Visualize search experiment traces")
    parser.add_argument("--trace_path", type=str, required=True, help="Path to trace JSON file")
    parser.add_argument("--data_root", type=str, default=None, help="Path to dataset for point clouds")
    parser.add_argument("--output_dir", type=str, default="viz_output/", help="Output directory")
    parser.add_argument("--sample_idx", type=int, default=0, help="Which sample to visualize")
    parser.add_argument("--fps", type=int, default=4, help="FPS for GIF/MP4")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load traces
    traces = load_traces(args.trace_path)
    grouped = group_traces_by_sample(traces)

    if args.sample_idx not in grouped:
        print(f"Sample {args.sample_idx} not found in traces. Available: {list(grouped.keys())}")
        return

    sample_traces = grouped[args.sample_idx]
    tree_data = build_tree_structure(sample_traces)

    # Load fragment point clouds
    if args.data_root:
        fragment_points = load_fragment_points_from_data(args.data_root, args.sample_idx)
    else:
        fragment_points = {i: np.random.randn(500, 3) * 0.1 for i in range(10)}

    # Determine reference index
    consensus = tree_data["consensus"]
    if consensus:
        consensus_frags = consensus.get("consensus_fragments", [])
        ref_idx = consensus_frags[0] if consensus_frags else 0
    else:
        ref_idx = 0

    # 1. Tree Diagram
    tree_path = os.path.join(args.output_dir, f"tree_sample_{args.sample_idx}.png")
    draw_tree_diagram(tree_data, tree_path)

    # 2. Assembly GIF
    gif_path = os.path.join(args.output_dir, f"assembly_sample_{args.sample_idx}.gif")
    create_assembly_gif(tree_data, fragment_points, ref_idx, gif_path, fps=args.fps)

    # 3. Assembly MP4
    mp4_path = os.path.join(args.output_dir, f"assembly_sample_{args.sample_idx}.mp4")
    create_assembly_mp4(tree_data, fragment_points, ref_idx, mp4_path, fps=args.fps)

    # 4. Summary report
    summary_path = os.path.join(args.output_dir, f"summary_sample_{args.sample_idx}.txt")

    mcts_steps = [t for t in sample_traces if t["type"] == "mcts_step"]
    consensus_entries = [t for t in sample_traces if t["type"] == "mcts_consensus"]
    fm_entries = [t for t in sample_traces if t["type"] == "flow_matching_result"]
    anncur_entries = [t for t in sample_traces if t["type"] == "anncur_search"]

    with open(summary_path, "w") as f:
        f.write(f"=== Search Trace Summary (Sample {args.sample_idx}) ===\n\n")

        if len(anncur_entries) > 0:
            f.write("ANNCUR Search Entries:\n")
            for entry in anncur_entries:
                f.write(f"  Query fragment: {entry['query_fragment']}\n")
                f.write(f"  Selected Top-K: {entry['selected_top_k']}\n")
                f.write(f"  Top-K Scores: {entry['top_k_scores']}\n\n")

        if len(mcts_steps) > 0:
            f.write("MCTS Expansion Scores:\n")

            for entry in mcts_steps:
                f.write(
                    f"  Step {entry['step']} | Beam {entry['beam_id']} | "
                    f"Current fragments: {entry['selected_fragments']}\n"
                )

                if "candidate_anncur_scores" in entry:
                    f.write(f"    ANNCUR scores: {entry['candidate_anncur_scores']}\n")

                if "candidate_tree_scores" in entry:
                    f.write(f"    Tree scores: {entry['candidate_tree_scores']}\n")

                if "candidate_combined_scores" in entry:
                    f.write(f"    Combined scores: {entry['candidate_combined_scores']}\n")

                if "candidate_poses" in entry:
                    f.write("    First pose estimates:\n")
                    for frag_id, pose in entry["candidate_poses"].items():
                        f.write(f"      Fragment {frag_id}: {pose}\n")

                f.write("\n")

        if len(consensus_entries) > 0:
            consensus = consensus_entries[0]

            f.write("MCTS Consensus:\n")
            f.write(f"  Beam paths: {consensus['beam_paths']}\n")
            f.write(f"  Beam scores: {consensus['beam_scores']}\n")
            f.write(f"  Vote counts: {consensus['frag_vote_counts']}\n")
            f.write(f"  Threshold: {consensus['consensus_threshold']}\n")
            f.write(f"  Consensus fragments: {consensus['consensus_fragments']}\n")

            if "consensus_poses" in consensus:
                f.write("  Consensus first poses:\n")
                for frag_id, pose in consensus["consensus_poses"].items():
                    f.write(f"    Fragment {frag_id}: {pose}\n")

            f.write("\n")

        if len(fm_entries) > 0:
            fm = fm_entries[0]

            f.write("Flow Matching Result:\n")
            f.write(f"  Fragments: {fm['fragment_ids']}\n")
            f.write("  Initial poses:\n")

            for frag_id, pose in fm["initial_poses"].items():
                f.write(f"    Fragment {frag_id}: {pose}\n")

            f.write("  Final poses:\n")

            for frag_id, pose in fm["final_poses"].items():
                f.write(f"    Fragment {frag_id}: {pose}\n")

            f.write("  GT poses:\n")

            for frag_id, pose in fm["gt_poses"].items():
                f.write(f"    Fragment {frag_id}: {pose}\n")

    print(f"Summary saved to {summary_path}")
    print(f"\nAll outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()