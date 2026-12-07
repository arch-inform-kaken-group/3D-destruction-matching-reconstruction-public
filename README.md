# Jomon Pottery Reassembly with GARF (LoRA Fine-Tuning)

Fragment are generated from 85 Jomon pots, LoRA fine-tune of [**GARF**](https://arxiv.org/abs/2504.05400) on an RTX4070Ti (16GB VRAM),
test inference is run on 10 held-out pots, and render reconstruction videos.

## Visuals & Metrics

| Sampling Method </br> $\text{ }$ | RMSE(Rotation) $\downarrow$ </br> degree | RMSE(Translation) $\downarrow$ </br> $×10^{−2}$ | PA $\uparrow$ </br> % | Chamfer Distance $\downarrow$ </br> $×10^{−3}$ |
| :-- | :-- | :-- | :-- | :-- |
| Furthest Point | 5.44 | 2.33 | 0.97 | 0.66 |
| Weighted Poisson Disk | 5.25 | 2.11 | 0.99 | 0.78 |
| Poisson Disk | **3.33** | **1.46** | **1.00** | **0.58** |

*PA is the percentage of correctly assembled fragments, where the per-fragment chamfer distance is below 0.01*

### Poisson Disk Sampling

**9 of the held out potteries.**

<p align="center">
  <img src="media/poisson/collage_3x3.gif" alt="3x3 collage of Jomon pottery reassembly animations" width="72%" />
</p>

**Individual reassembly videos for poisson disk sampling**

<table align="center">
  <tr>
    <td width="33%">
      <video src="https://github.com/user-attachments/assets/c00da6dd-b0cf-4cd5-84c8-966efd6ca2ea" controls></video>
    </td>
    <td width="33%">
      <video src="https://github.com/user-attachments/assets/c9216f4f-7705-4d53-b45a-430b207d035f" controls></video>
    </td>
    <td width="33%">
      <video src="https://github.com/user-attachments/assets/fdb8c404-9ab9-4f0a-89bc-8a3343c2b941" controls></video>
    </td>
  </tr>
</table>

### Weighted Poisson Disk Sampling
<details>
<summary>Expand to see Gif</summary>
<p align="center">
  <img src="media/wpd/collage_3x3.gif" alt="3x3 collage of Jomon pottery reassembly animations" width="72%" />
</p>
</details>

### Furthest Point Sampling
<details>
<summary>Expand to see Gif</summary>
<p align="center">
  <img src="media/fps/collage_3x3.gif" alt="3x3 collage of Jomon pottery reassembly animations" width="72%" />
</p>
</details>

</br>

## **Pipeline & architecture diagrams:**

<p align="center">
  <img src="media/Search_Reconstruction_Diagrams.png" alt="Destruction Pipeline" width="48%" />
</p>

# Usage

## 1. Environment Setup

Install dependencies using `uv` and activate the environment:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
cd GARF
uv sync                 # base deps
uv sync --extra post    # flash-attn, pytorch3d, torch-scatter, torch-cluster
source .venv/bin/activate
```
*Place the base `GARF.ckpt` in `GARF/output/`.*

## 2. Base Pipeline (LoRA Fine-Tuning & Inference)

Train the LoRA adapters on the 75 training pots and run inference on the 10 held-out pots.
```bash
cd GARF
chmod +x scripts/train_jomon.sh scripts/infer_jomon.sh

# Train LoRA (Outputs to logs/GARF-Jomon/<run>/checkpoints/last.ckpt)
bash scripts/train_jomon.sh      

# Run Flow-Matching Inference (Outputs to logs/GARF-Jomon/<run>/json_results/)
bash scripts/infer_jomon.sh      
```

## 3. Animation & Collage Rendering (Optional)

Generate the final destructed meshes and render the 3x3 collage videos.
```bash
# 1. Destruct intact meshes into fragments
python src/destruct.py -i pottery -o fragmented_v1 -n 8 --num-samples 50000 --seed 42

# 2. Render MP4s and build the collage GIF
python src/render_local.py --jomon_data ./GARF/fragmented_v1 --results ./GARF/logs/GARF-Jomon/jomon_infer/version_0/json_results --out ./animations --device cuda
```

## 4. Fragment Search Experiments (adaCUR & MCTS)

Three **separately trained** search heads guide assembly. The GARF
PointTransformerV3 backbone and flow-matching denoiser stay frozen; only the
search heads train.

| `search_type` | Head | Training objective | Inference |
| :-- | :-- | :-- | :-- |
| `ce` | `FragmentCrossEncoder` + `DualEncoder` | adjacency BCE + DE distillation | **annCUR / adaCUR** retrieval under a budget of exact cross-encoder calls |
| `mcts_fp` | `TreeSearchScorer` | pose MSE + match BCE + critic BCE + **STOP** BCE | MCTS, first pose, no refinement |
| `mcts_fmp` | `TreeSearchScorer` | all of the above **+ critic BCE at FM-refined poses** | MCTS, pose refined by iterating GARF flow matching, plateau-stopped |

MCTS uses PUCT selection with visit counts, adaCUR-retrieved candidate batches,
and a **learned STOP action** — termination is decided by the completeness head,
not a depth cap.

> **Checkpoints from the previous `anncur` / `mcts` / `mcts_plateau` layout are
> architecturally incompatible** (the scorer gained `stop_feat` + `stop_head`).
> Remove them and retrain.

```bash
chmod +x scripts/*.sh

bash scripts/train_search.sh

# 1. Train all three heads -> output/search_checkpoints/{ce,mcts_fp,mcts_fmp}/
MAX_EPOCHS=100 EARLY_STOP=15 bash scripts/train_search.sh
#    one arm only:
SEARCH_TYPES=mcts_fmp MAX_EPOCHS=100 bash scripts/train_search.sh

# 2. Exp 1 — retrieval (adaCUR). METHOD=adacur|anncur|brute|de
bash scripts/eval_retrieval.sh
METHOD=anncur CE_BUDGET=8 bash scripts/eval_retrieval.sh

# 3. Exp 2 — MCTS + first pose (learned STOP)
bash scripts/eval_mcts_first_pose.sh

# 4. Exp 3 — MCTS + flow-matching plateau
SIMS=16 FM_ITERS=2 bash scripts/eval_mcts_fm_plateau.sh   # cheap smoke
bash scripts/eval_mcts_fm_plateau.sh

# 5. Full six-arm ablation + comparison table (identical fractures and seed)
bash scripts/test_search.sh
MIXED_POOL=true bash scripts/test_search.sh   # distractor pools: where adaCUR pays off
```

Every arm writes execution traces to `traces/<arm>/` and GARF-identical metrics
(Part Accuracy, shape Chamfer distance, RMSE(R), RMSE(T)). Retrieval arms also
report **Recall@B_CE** against brute-force cross-encoder ranking and the exact
CE-call count; MCTS arms report `n_placed`, `stopped_early`, `stop_prob` and
FM-call count. Fragments the search never placed keep an identity pose and fail
the per-part Chamfer threshold — no filtering is applied.

`scripts/test_search.sh` writes `logs/search_test/{per_object.csv,summary.csv,
comparison.md,runtime.csv}`

## 5. Search Trace Visualization

```bash
# MCTS trees (visit counts N and Q), adaCUR round plots, FM plateau curves,
# assembly GIF + orbit MP4, and a per-fragment text summary.
bash scripts/viz_traces.sh
SAMPLE_IDX=3 FPS=6 bash scripts/viz_traces.sh
```

Fragments are regenerated with `JomonDataset` from the dataset arguments stored
in each trace's `run_config`, so the rendered geometry is exactly what was
scored (test seeds are deterministic).

Outputs land in `viz_output/<arm>/` for `retrieval_adacur`, `retrieval_anncur`,
`retrieval_brute`, `retrieval_de`, `mcts_first_pose`, `mcts_fm_plateau`:

```
tree_sample_N.png       MCTS tree; STOP nodes labelled, chosen path highlighted
cur_sample_N.png        adaCUR rounds: score distribution + new anchors
plateau_sample_N.png    critic score vs flow-matching iteration
assembly_sample_N.gif   fragment-by-fragment placement + flow-matched assembly
assembly_sample_N.mp4   placement sequence + 360° orbit
summary_sample_N.txt    scores, poses, per-part Chamfer distances, metrics
```
