import json
from pathlib import Path
from typing import Dict, List, Any, Optional


class SearchTracer:
    """
    Records full execution traces for search experiments.

    Saved traces include:
        - MCTS beam expansions
        - ANNCUR scores
        - tree-search pose scores
        - combined scores
        - first pose estimates
        - consensus voting
        - flow matching initial/final poses
    """

    def __init__(self, save_dir: str, experiment_name: str):
        self.save_dir = Path(save_dir) / experiment_name
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.traces: List[Dict] = []

    def record_mcts_step(
        self,
        sample_idx: int,
        step: int,
        beam_id: int,
        selected_fragments: List[int],
        candidate_scores: Dict[int, float],
        candidate_poses: Dict[int, Any],
        cumulative_score: float,
        match_prob: float,
        candidate_anncur_scores: Optional[Dict[int, float]] = None,
        candidate_tree_scores: Optional[Dict[int, float]] = None,
        candidate_combined_scores: Optional[Dict[int, float]] = None,
        search_backend: str = "anncur+tree",
    ):
        """
        Record one beam search expansion step.

        candidate_scores is kept for backward compatibility and should usually
        contain the final combined scores.
        """
        entry = {
            "type": "mcts_step",
            "sample_idx": sample_idx,
            "step": step,
            "beam_id": beam_id,
            "selected_fragments": selected_fragments,
            "candidate_scores": {str(k): float(v) for k, v in candidate_scores.items()},
            "candidate_poses": {
                str(k): v.tolist() if hasattr(v, "tolist") else v
                for k, v in candidate_poses.items()
            },
            "cumulative_score": float(cumulative_score),
            "match_prob": float(match_prob),
            "search_backend": search_backend,
        }

        if candidate_anncur_scores is not None:
            entry["candidate_anncur_scores"] = {
                str(k): float(v) for k, v in candidate_anncur_scores.items()
            }

        if candidate_tree_scores is not None:
            entry["candidate_tree_scores"] = {
                str(k): float(v) for k, v in candidate_tree_scores.items()
            }

        if candidate_combined_scores is not None:
            entry["candidate_combined_scores"] = {
                str(k): float(v) for k, v in candidate_combined_scores.items()
            }

        self.traces.append(entry)

    def record_mcts_consensus(
        self,
        sample_idx: int,
        beam_paths: List[List[int]],
        beam_scores: List[float],
        frag_vote_counts: Dict[int, int],
        consensus_threshold: int,
        consensus_fragments: List[int],
        consensus_poses: Optional[Dict[int, Any]] = None,
    ):
        entry = {
            "type": "mcts_consensus",
            "sample_idx": sample_idx,
            "beam_paths": beam_paths,
            "beam_scores": [float(s) for s in beam_scores],
            "frag_vote_counts": {str(k): int(v) for k, v in frag_vote_counts.items()},
            "consensus_threshold": int(consensus_threshold),
            "consensus_fragments": [int(x) for x in consensus_fragments],
        }

        if consensus_poses is not None:
            entry["consensus_poses"] = {
                str(k): v.tolist() if hasattr(v, "tolist") else v
                for k, v in consensus_poses.items()
            }

        self.traces.append(entry)

    def record_anncur_search(
        self,
        sample_idx: int,
        query_fragment: int,
        all_scores: Dict[int, float],
        selected_top_k: List[int],
        top_k_scores: List[float],
    ):
        self.traces.append(
            {
                "type": "anncur_search",
                "sample_idx": sample_idx,
                "query_fragment": int(query_fragment),
                "all_scores": {str(k): float(v) for k, v in all_scores.items()},
                "selected_top_k": [int(x) for x in selected_top_k],
                "top_k_scores": [float(x) for x in top_k_scores],
            }
        )

    def record_flow_matching_result(
        self,
        sample_idx: int,
        fragment_ids: List[int],
        initial_poses: Dict[int, Any],
        final_poses: Dict[int, Any],
        gt_poses: Dict[int, Any],
    ):
        self.traces.append(
            {
                "type": "flow_matching_result",
                "sample_idx": sample_idx,
                "fragment_ids": [int(x) for x in fragment_ids],
                "initial_poses": {
                    str(k): v.tolist() if hasattr(v, "tolist") else v
                    for k, v in initial_poses.items()
                },
                "final_poses": {
                    str(k): v.tolist() if hasattr(v, "tolist") else v
                    for k, v in final_poses.items()
                },
                "gt_poses": {
                    str(k): v.tolist() if hasattr(v, "tolist") else v
                    for k, v in gt_poses.items()
                },
            }
        )

    def save(self, filename: str = "search_traces.json"):
        out_path = self.save_dir / filename
        with open(out_path, "w") as f:
            json.dump(self.traces, f, indent=2)

        print(f"Saved {len(self.traces)} trace entries to {out_path}")

    @staticmethod
    def load(path: str):
        with open(path, "r") as f:
            return json.load(f)