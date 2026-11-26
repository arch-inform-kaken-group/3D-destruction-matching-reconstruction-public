"""
Execution traces.  Entry types:
  run_config            dataset args + eval settings (viz regenerates fragments)
  cur_round             adaCUR/annCUR round: new anchors, scores, CE calls
  retrieval_result      top-k, budget, CE calls, Recall@budget, selection precision
  mcts_expand           one expansion: path, action, prior, pose, value, FM iters
  mcts_final            visit counts / Q per node, chosen path, FM calls
  flow_matching_result  poses + per-part Chamfer + object metrics
"""
import json
from pathlib import Path


def _poses(d):
    return {str(k): (v.tolist() if hasattr(v, "tolist") else list(v))
            for k, v in d.items() if v is not None}


def _scores(d):
    return {str(k): float(v) for k, v in d.items()}


class SearchTracer:
    def __init__(self, save_dir, experiment_name):
        self.save_dir = Path(save_dir) / experiment_name
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.traces = []

    def record_run_config(self, dataset_kwargs, eval_kwargs):
        self.traces.append({"type": "run_config", "sample_idx": -1,
                            "dataset": dataset_kwargs, "eval": eval_kwargs})

    def record_cur_round(self, sid, e):
        self.traces.append({"type": "cur_round", "sample_idx": sid,
                            "round": e["round"],
                            "new_anchor_ids": [int(x) for x in e["new"]],
                            "anchor_ids": [int(x) for x in e["anchors"]],
                            "scores": _scores(e["scores"]),
                            "ce_calls": int(e["ce_calls"])})

    def record_retrieval_result(self, sid, name, ds_idx, method, query_fragment,
                                selected, scores, budget, ce_calls,
                                recall_at_budget=None, true_topk=None,
                                sel_precision=None, sel_recall=None):
        e = {"type": "retrieval_result", "sample_idx": sid, "object_name": str(name),
             "dataset_index": int(ds_idx), "method": method,
             "query_fragment": int(query_fragment),
             "selected": [int(x) for x in selected], "scores": _scores(scores),
             "budget": int(budget), "ce_calls": int(ce_calls)}
        for k, v in (("recall_at_budget", recall_at_budget),
                     ("sel_precision", sel_precision), ("sel_recall", sel_recall)):
            if v is not None:
                e[k] = float(v)
        if true_topk is not None:
            e["true_topk"] = [int(x) for x in true_topk]
        self.traces.append(e)

    def record_mcts_expand(self, sid, e):
        self.traces.append({"type": "mcts_expand", "sample_idx": sid,
                            "sim": int(e["sim"]), "path": [int(x) for x in e["path"]],
                            "action": int(e["action"]), "prior": float(e["prior"]),
                            "pose": [float(x) for x in e["pose"]],
                            "value": float(e["value"]), "critic": float(e["critic"]),
                            "fm_iters": int(e["fm_iters"]),
                            "critic_history": [float(x) for x in e["critic_history"]],
                            "fm_calls": int(e["fm_calls"]),                             "is_stop": bool(e.get("is_stop", False)),
                            "ce_calls": int(e.get("ce_calls", 0)),})

    def record_mcts_final(self, sid, name, ds_idx, res,
                          sel_precision=None, sel_recall=None):
        e = {"type": "mcts_final", "sample_idx": sid, "object_name": str(name),
             "dataset_index": int(ds_idx),
             "chosen_path": [int(x) for x in res["chosen"]],
             "poses": _poses(res["poses"]),
             "nodes": [{"path": [int(x) for x in n["path"]], "N": int(n["N"]),
                        "Q": float(n["Q"]), "prior": float(n["prior"]), "action": int(n["action"]), "is_stop": bool(n["is_stop"])}
                       for n in res["nodes"]],
             "fm_calls": int(res["fm_calls"]), "sims": int(res["sims"])}
        e["stopped_early"] = bool(res.get("stopped_early", False))
        e["stop_prob"] = float(res.get("stop_prob", 0.0))
        e["n_placed"] = int(res.get("n_placed", len(res["chosen"])))
        e["ce_calls"] = int(res.get("ce_calls", 0))
        if sel_precision is not None:
            e["sel_precision"] = float(sel_precision)
        if sel_recall is not None:
            e["sel_recall"] = float(sel_recall)
        self.traces.append(e)

    def record_flow_matching_result(self, sid, ids, initial, final, gt, name, ds_idx):
        self.traces.append({"type": "flow_matching_result", "sample_idx": sid,
                            "object_name": str(name), "dataset_index": int(ds_idx),
                            "fragment_ids": [int(x) for x in ids],
                            "initial_poses": _poses(initial),
                            "final_poses": _poses(final), "gt_poses": _poses(gt)})

    def attach_metrics(self, name, **kw):
        for e in reversed(self.traces):
            if e["type"] == "flow_matching_result" and e["object_name"] == str(name):
                e.update(kw)
                return

    def save(self, filename):
        p = self.save_dir / filename
        with open(p, "w") as f:
            json.dump(self.traces, f, indent=2)
        print(f"[TRACE] {len(self.traces)} entries -> {p}")

    @staticmethod
    def load(path):
        with open(path) as f:
            return json.load(f)