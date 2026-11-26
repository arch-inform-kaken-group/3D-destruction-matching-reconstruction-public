"""Compare search arms on the held-out pots; verify dataset parity first."""
import argparse
import csv
import json
import os
from collections import defaultdict

TRACE_PATHS = {
    "retrieval_adacur": ("retrieval_adacur", "retrieval_traces.json"),
    "retrieval_anncur": ("retrieval_anncur", "retrieval_traces.json"),
    "retrieval_brute": ("retrieval_brute", "retrieval_traces.json"),
    "retrieval_de": ("retrieval_de", "retrieval_traces.json"),
    "mcts_first_pose": ("mcts_first_pose", "mcts_traces.json"),
    "mcts_fm_plateau": ("mcts_fm_plateau", "mcts_traces.json"),
}
DISPLAY = {
    "retrieval_adacur": "adaCUR + FM",
    "retrieval_anncur": "annCUR + FM",
    "retrieval_brute": "Brute CE + FM",
    "retrieval_de": "DualEnc + FM",
    "mcts_first_pose": "MCTS first pose",
    "mcts_fm_plateau": "MCTS + FM plateau",
}


def load_arm(trace_dir, arm):
    sub, fn = TRACE_PATHS[arm]
    p = os.path.join(trace_dir, sub, fn)
    if not os.path.isfile(p):
        return None
    with open(p) as f:
        entries = json.load(f)
    cfg = next((e for e in entries if e["type"] == "run_config"), None)
    samples = defaultdict(list)
    for e in entries:
        if e["type"] != "run_config":
            samples[e["sample_idx"]].append(e)
    return {"path": p, "run_config": cfg, "samples": samples}


def signature(cfg):
    if cfg is None:
        return None
    ds = cfg.get("dataset", {})
    keys = ("pottery_dir", "held_out", "num_fragments", "min_fragments",
            "num_points_to_sample", "min_points_per_part", "max_parts", "min_parts",
            "mesh_sample_strategy", "include_fill", "fill_ratio", "wpd_detail_ratio",
            "wpd_curv_thresh", "fps_oversample", "destruct_num_samples",
            "destruct_stress_model", "destruct_grid_res", "destruct_jacobi_iters",
            "skip_fill", "test_base_seed")
    return tuple((k, ds.get(k)) for k in keys)


def summarise(arm, data):
    rows = []
    for sid, entries in sorted(data["samples"].items()):
        fm = next((e for e in entries if e["type"] == "flow_matching_result"), None)
        if fm is None:
            continue
        ret = next((e for e in entries if e["type"] == "retrieval_result"), None)
        fin = next((e for e in entries if e["type"] == "mcts_final"), None)
        src = ret or fin or {}
        pc = fm.get("part_correct", {})
        rows.append({
            "arm": arm, "sample_idx": sid,
            "object": fm.get("object_name", f"sample_{sid}"),
            "dataset_index": fm.get("dataset_index", -1),
            "gt_parts": len(pc), "assembled_parts": len(fm.get("fragment_ids", [])),
            "correct_parts": sum(1 for v in pc.values() if v),
            "part_acc": fm.get("part_acc"), "shape_cd": fm.get("shape_cd"),
            "rmse_r": fm.get("rmse_r"), "rmse_t": fm.get("rmse_t"),
            "recall_at_budget": src.get("recall_at_budget"),
            "sel_precision": src.get("sel_precision"),
            "sel_recall": src.get("sel_recall"),
            "ce_calls": src.get("ce_calls"), "fm_calls": src.get("fm_calls"),
            "sims": src.get("sims"), "n_placed": src.get("n_placed"),
            "stopped_early": src.get("stopped_early"),
        })

    def mean(k):
        v = [r[k] for r in rows if isinstance(r[k], (int, float))]
        return sum(v) / len(v) if v else None

    s = {"arm": arm, "objects": len(rows)}
    for k in ("part_acc", "shape_cd", "rmse_r", "rmse_t", "recall_at_budget",
              "sel_precision", "sel_recall", "ce_calls", "fm_calls", "sims",
              "n_placed", "stopped_early", "gt_parts", "assembled_parts"):
        s[k] = mean(k)
    return rows, s


def check_comparability(arms):
    w = []
    sigs = {a: signature(d["run_config"]) for a, d in arms.items()}
    if any(s is None for s in sigs.values()):
        w.append("some traces lack run_config; cannot verify dataset parity")
    if len({s for s in sigs.values() if s is not None}) > 1:
        w.append("dataset settings differ across arms -- fractures NOT identical")
    sets = {}
    for a, d in arms.items():
        idx = set()
        for es in d["samples"].values():
            fm = next((e for e in es if e["type"] == "flow_matching_result"), None)
            if fm and "dataset_index" in fm:
                idx.add(fm["dataset_index"])
        sets[a] = idx
    union = set().union(*sets.values()) if sets else set()
    for a, idx in sets.items():
        if idx != union:
            w.append(f"{a} missing objects {sorted(union - idx)}")
    return w


def fmt(v, spec=".4f"):
    return format(v, spec) if isinstance(v, (int, float)) else "n/a"


def table(summaries):
    h = (f"{'arm':<20}{'objs':>5}{'PA':>9}{'shapeCD':>11}{'RMSE_R':>9}"
         f"{'RMSE_T':>9}{'Recall@B':>10}{'placed':>8}{'CE':>7}{'FM':>7}")
    print(h); print("-" * len(h))
    for s in summaries:
        print(f"{DISPLAY.get(s['arm'], s['arm']):<20}{s['objects']:>5}"
              f"{fmt(s['part_acc']):>9}{fmt(s['shape_cd'], '.6f'):>11}"
              f"{fmt(s['rmse_r'], '.3f'):>9}{fmt(s['rmse_t']):>9}"
              f"{fmt(s['recall_at_budget'], '.3f'):>10}"
              f"{fmt(s['n_placed'], '.1f'):>8}"
              f"{fmt(s['ce_calls'], '.1f'):>7}{fmt(s['fm_calls'], '.1f'):>7}")


def markdown(summaries, path, warnings):
    with open(path, "w") as f:
        f.write("| Search method | RMSE(R) deg | RMSE(T) x1e-2 | PA | CD x1e-3 | Recall@B | placed | CE | FM |\n")
        f.write("| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |\n")
        for s in summaries:
            rt = fmt(s["rmse_t"] * 100, ".2f") if s["rmse_t"] is not None else "n/a"
            cd = fmt(s["shape_cd"] * 1000, ".2f") if s["shape_cd"] is not None else "n/a"
            f.write(f"| {DISPLAY.get(s['arm'], s['arm'])} | {fmt(s['rmse_r'], '.2f')} | {rt} "
                    f"| {fmt(s['part_acc'], '.3f')} | {cd} "
                    f"| {fmt(s['recall_at_budget'], '.3f')} | {fmt(s['n_placed'], '.1f')} "
                    f"| {fmt(s['ce_calls'], '.1f')} | {fmt(s['fm_calls'], '.1f')} |\n")
        if warnings:
            f.write("\n**Comparability warnings**\n")
            for x in warnings:
                f.write(f"- {x}\n")
    print(f"[OUT] markdown -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace_dir", default="traces")
    ap.add_argument("--arms", nargs="+", required=True, choices=sorted(TRACE_PATHS))
    ap.add_argument("--output_dir", default="logs/search_test")
    a = ap.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    data = {}
    for arm in a.arms:
        d = load_arm(a.trace_dir, arm)
        if d is None:
            print(f"[SKIP] {arm}: no trace")
            continue
        data[arm] = d
        print(f"[IN ] {arm}: {d['path']}")
    if not data:
        raise SystemExit("no traces found")
    warns = check_comparability(data)
    for x in warns:
        print(f"[WARN] {x}")
    rows, summaries = [], []
    for arm in a.arms:
        if arm in data:
            r, s = summarise(arm, data[arm])
            rows += r; summaries.append(s)
    print(); table(summaries); print()
    fields = ["arm", "sample_idx", "object", "dataset_index", "gt_parts",
              "assembled_parts", "correct_parts", "part_acc", "shape_cd",
              "rmse_r", "rmse_t", "recall_at_budget", "sel_precision",
              "sel_recall", "ce_calls", "fm_calls", "sims", "n_placed", "stopped_early"]
    with open(os.path.join(a.output_dir, "per_object.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    sf = ["arm", "objects", "part_acc", "shape_cd", "rmse_r", "rmse_t",
          "recall_at_budget", "sel_precision", "sel_recall", "ce_calls",
          "fm_calls", "sims", "n_placed", "stopped_early", "gt_parts", "assembled_parts"]
    with open(os.path.join(a.output_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sf); w.writeheader(); w.writerows(summaries)
    markdown(summaries, os.path.join(a.output_dir, "comparison.md"), warns)
    print(f"[OUT] csv -> {a.output_dir}/")


if __name__ == "__main__":
    main()